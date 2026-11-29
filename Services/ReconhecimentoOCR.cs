
using TesseractOCR;
using OpenCvSharp;
using System.Globalization;
using System.Text.RegularExpressions;

namespace ValidacaoCNH.Services;

public record LeituraCampoOCR(string Valor, float Confianca);

public class ReconhecimentoOCR : IDisposable
{
    private readonly Engine mecanismoOCR;

    public ReconhecimentoOCR()
    {
        string caminhoTessdata = Path.Combine(
            AppContext.BaseDirectory,
            "tessdata"
        );

        mecanismoOCR = new Engine(
            caminhoTessdata,
            TesseractOCR.Enums.Language.Portuguese
        );
    }

    // Executa o reconhecimento considerando uma única linha de texto
    public string ReconhecerTexto(Mat imagem)
    {
        return ReconhecerTextoComConfianca(imagem).Texto;
    }

    // Uma mesma instância do Tesseract nunca deve executar leituras simultâneas.
    private readonly object bloqueioOCR = new();

    // Toda leitura redefine a whitelist para não contaminar a próxima leitura.
    public (string Texto, float Confianca) ReconhecerTextoComConfianca(
        Mat imagem, string? caracteresPermitidos = null,
        TesseractOCR.Enums.PageSegMode modo = TesseractOCR.Enums.PageSegMode.SingleLine)
    {
        if (imagem.Empty())
            throw new ArgumentException("A imagem recebida está vazia.");

        if (!Cv2.ImEncode(".png", imagem, out byte[] imagemBytes))
            throw new InvalidOperationException("Não foi possível preparar o PNG para OCR.");

        using var imagemOCR = TesseractOCR.Pix.Image.LoadFromMemory(imagemBytes);

        lock (bloqueioOCR)
        {
            bool configurado = mecanismoOCR.SetVariable(
                "tessedit_char_whitelist", caracteresPermitidos ?? "");

            if (!configurado)
                throw new InvalidOperationException("Não foi possível configurar o Tesseract.");

            using var pagina = mecanismoOCR.Process(
                imagemOCR, modo);

            string texto = pagina.Text?.Trim() ?? "";
            float confianca = pagina.MeanConfidence;
            return (texto, float.IsFinite(confianca) ? Math.Clamp(confianca, 0f, 1f) : 0f);
        }
    }

    // Converte a imagem para escala de cinza
    private Mat ConverterParaCinza(Mat imagem)
    {
        if (imagem.Empty())
        {
            throw new ArgumentException(
                "A imagem recebida está vazia."
            );
        }

        Mat imagemCinza = new Mat();

        if (imagem.Channels() == 1)
        {
            imagem.CopyTo(imagemCinza);
        }
        else if (imagem.Channels() == 3)
        {
            Cv2.CvtColor(
                imagem,
                imagemCinza,
                ColorConversionCodes.BGR2GRAY
            );
        }
        else if (imagem.Channels() == 4)
        {
            Cv2.CvtColor(
                imagem,
                imagemCinza,
                ColorConversionCodes.BGRA2GRAY
            );
        }
        else
        {
            imagemCinza.Dispose();

            throw new ArgumentException(
                "Formato de imagem não suportado pelo OCR."
            );
        }

        return imagemCinza;
    }

    // Prepara a região para melhorar a leitura dos caracteres
    private Mat PrepararImagemOCR(Mat imagem, int escala = 3)
    {
        using Mat imagemCinza = ConverterParaCinza(imagem);
        using Mat imagemSemRuido = new Mat();

        // Reduz ruídos preservando as bordas das letras
        Cv2.BilateralFilter(
            imagemCinza,
            imagemSemRuido,
            5,
            40,
            40
        );

        using Mat imagemContraste = new Mat();

        // Melhora o contraste local dos caracteres
        using var clahe = Cv2.CreateCLAHE(
            clipLimit: 2.0,
            tileGridSize: new OpenCvSharp.Size(8, 8)
        );

        clahe.Apply(
            imagemSemRuido,
            imagemContraste
        );

        using Mat imagemAmpliada = new Mat();

        // Amplia os caracteres para facilitar o OCR
        Cv2.Resize(
            imagemContraste,
            imagemAmpliada,
            new OpenCvSharp.Size(
                imagemContraste.Width * escala,
                imagemContraste.Height * escala
            ),
            interpolation: InterpolationFlags.Cubic
        );

        Mat imagemFinal = new Mat();

        // Adiciona margem branca ao redor do texto
        Cv2.CopyMakeBorder(
            imagemAmpliada,
            imagemFinal,
            20,
            20,
            20,
            20,
            BorderTypes.Constant,
            new Scalar(255)
        );

        return imagemFinal;
    }

    // Cria uma versão binarizada para testar outra leitura
    private Mat BinarizarImagem(Mat imagem)
    {
        Mat imagemBinaria = new Mat();

        Cv2.Threshold(
            imagem,
            imagemBinaria,
            0,
            255,
            ThresholdTypes.Binary | ThresholdTypes.Otsu
        );

        return imagemBinaria;
    }

    // Reconhece o nome utilizando duas versões da imagem
    public string ReconhecerNome(Mat imagem) => LerNomeComConfianca(imagem).Valor;

    public LeituraCampoOCR LerNomeComConfianca(Mat imagem)
    {
        // Testa recorte original, escala de cinza ampliada e Otsu.
        LeituraCampoOCR melhor = new("", 0);
        foreach (var tentativa in ObterTentativas(imagem, removerRotulo: true)
            .Concat(ObterTentativasValorIsolado(imagem)))
        {
            using (tentativa)
            {
                var leitura = ReconhecerTextoComConfianca(tentativa);
                string texto = LimparNome(leitura.Texto);
                // Não selecionar rótulos isolados nem texto muito curto.
                if (texto.Length < 8 || ContarPalavras(texto) < 2)
                    continue;
                if (leitura.Confianca > melhor.Confianca ||
                    (melhor.Valor.Length == 0 && leitura.Confianca == 0))
                {
                    melhor = new(texto, leitura.Confianca);
                }
            }
        }
        return melhor;
    }

    private string LimparNome(string texto)
    {
        // Mantém letras e espaços
        string nome = Regex.Replace(
            texto.ToUpperInvariant(),
            @"[^\p{L}\s]",
            " "
        );

        // Remove espaços duplicados
        return Regex.Replace(
            nome,
            @"\s+",
            " "
        ).Trim();
    }

    private int ContarPalavras(string texto)
    {
        if (string.IsNullOrWhiteSpace(texto))
        {
            return 0;
        }

        return texto.Split(
            ' ',
            StringSplitOptions.RemoveEmptyEntries
        ).Length;
    }

    // Reconhece números mantendo somente os caracteres permitidos
    public string ReconhecerNumeros(Mat imagem)
    {
        string texto = ReconhecerTexto(imagem);

        return new string(
            texto
                .Where(c =>
                    char.IsDigit(c) ||
                    c == '.' ||
                    c == '-' ||
                    c == '/'
                )
                .ToArray()
        );
    }

    // Reconhece e valida o CPF
    public string ReconhecerCPF(Mat imagem) => LerCPFComConfianca(imagem).Valor;

    public LeituraCampoOCR LerCPFComConfianca(Mat imagem)
    {
        // Primeiro tenta CPF matematicamente válido, sem inventar dígitos.
        LeituraCampoOCR melhorValido = new("", 0);
        LeituraCampoOCR melhorCandidato = new("", 0);

        foreach (var tentativa in ObterTentativas(imagem, removerRotulo: true)
            .Concat(ObterTentativasValorIsolado(imagem)))
        {
            using (tentativa)
            {
                // O modo RawLine pode recuperar números que o SingleLine ignora.
                foreach (var modo in new[]
                {
                    TesseractOCR.Enums.PageSegMode.SingleLine,
                    TesseractOCR.Enums.PageSegMode.RawLine,
                    TesseractOCR.Enums.PageSegMode.SingleWord
                })
                {
                    var leitura = ReconhecerTextoComConfianca(
                        tentativa, "0123456789.- ", modo);

                    string digitos = Regex.Replace(leitura.Texto, @"\D", "");

                    // Diagnóstico sem alterar nem adivinhar o valor lido.
                    Console.WriteLine(
                        $"CPF candidato ({modo}): '{leitura.Texto}' | " +
                        $"dígitos: {digitos.Length} | confiança: {leitura.Confianca:F2}");

                    if (digitos.Length != 11)
                        continue;

                    if (ValidarCPF(digitos))
                    {
                        if (melhorValido.Valor.Length == 0 ||
                            leitura.Confianca > melhorValido.Confianca)
                        {
                            melhorValido = new(digitos, leitura.Confianca);
                        }
                    }
                    else if (melhorCandidato.Valor.Length == 0 ||
                             leitura.Confianca > melhorCandidato.Confianca)
                    {
                        // Um CPF de 11 dígitos lido mas com dígitos verificadores
                        // inválidos é informação NÃO confirmada. A validação final
                        // cabe ao ValidadorCnh e deve produzir revisão manual.
                        melhorCandidato = new(digitos, Math.Min(leitura.Confianca, 0.20f));
                    }
                }
            }
        }

        return melhorValido.Valor.Length > 0 ? melhorValido : melhorCandidato;
    }

    // Valida os dígitos verificadores do CPF
    private bool ValidarCPF(string cpf)
    {
        if (cpf.Length != 11 ||
            !cpf.All(c => c >= '0' && c <= '9'))
        {
            return false;
        }

        // Rejeita sequências com todos os dígitos iguais
        if (cpf.All(c => c == cpf[0]))
        {
            return false;
        }

        for (int tamanho = 9; tamanho <= 10; tamanho++)
        {
            int soma = 0;

            for (int i = 0; i < tamanho; i++)
            {
                soma += (cpf[i] - '0') * (tamanho + 1 - i);
            }

            int digito = (soma * 10) % 11;

            if (digito == 10)
            {
                digito = 0;
            }

            if (digito != cpf[tamanho] - '0')
            {
                return false;
            }
        }

        return true;
    }

    // Localiza automaticamente a última linha de texto
    // Útil quando o campo possui parte do rótulo superior
    private Mat ExtrairUltimaLinha(Mat imagem)
    {
        using Mat imagemCinza = ConverterParaCinza(imagem);
        using Mat imagemBinaria = new Mat();

        Cv2.Threshold(
            imagemCinza,
            imagemBinaria,
            0,
            255,
            ThresholdTypes.BinaryInv | ThresholdTypes.Otsu
        );

        int inicioLinha = -1;
        int fimLinha = -1;
        int inicioGrupo = -1;
        int ultimaLinhaComTexto = -1;

        // Detecta linhas que contêm caracteres escuros
        int minimoPixels = Math.Max(
            2,
            (int)(imagem.Width * 0.025)
        );

        // Calcula a quantidade de pixels brancos em cada linha
using Mat projecaoHorizontal = new Mat();

Cv2.Reduce(
    imagemBinaria,
    projecaoHorizontal,
    ReduceDimension.Column,
    ReduceTypes.Sum,
    MatType.CV_32S
);

// Armazena a altura para evitar consultas repetidas
int alturaImagem = imagemBinaria.Height;

for (int y = 0; y < alturaImagem; y++)
{
    int quantidadePixels =
        projecaoHorizontal.At<int>(y, 0) / 255;

    bool possuiTexto = quantidadePixels >= minimoPixels;

            if (possuiTexto)
            {
                if (inicioGrupo < 0)
                {
                    inicioGrupo = y;
                }

                ultimaLinhaComTexto = y;
            }
            else if (inicioGrupo >= 0 &&
                     y - ultimaLinhaComTexto > 3)
            {
                // Guarda a última faixa com altura suficiente
                if (ultimaLinhaComTexto - inicioGrupo >= 5)
                {
                    inicioLinha = inicioGrupo;
                    fimLinha = ultimaLinhaComTexto;
                }

                inicioGrupo = -1;
            }
        }

        // Trata a última faixa quando alcança o fim da imagem
        if (inicioGrupo >= 0 &&
            ultimaLinhaComTexto - inicioGrupo >= 5)
        {
            inicioLinha = inicioGrupo;
            fimLinha = ultimaLinhaComTexto;
        }

        // Se não encontrar uma linha confiável,
        // mantém o recorte original
        if (inicioLinha < 0 || fimLinha < inicioLinha)
        {
            return imagem.Clone();
        }

        int margem = 3;

        int yInicial = Math.Max(0, inicioLinha - margem);

        int yFinal = Math.Min(
            imagem.Height,
            fimLinha + margem + 1
        );

        return RecortarRegiao(
            imagem,
            0,
            yInicial,
            imagem.Width,
            yFinal - yInicial
        );
    }

    // Reconhece uma data no formato dd/MM/aaaa
    public string ReconhecerDataNascimento(Mat imagem) =>
        LerDataNascimentoComConfianca(imagem).Valor;

    public LeituraCampoOCR LerDataNascimentoComConfianca(Mat imagem) =>
        LerDataComConfianca(imagem, permitirFuturo: false);

    // Recorta uma região da imagem
    public Mat RecortarRegiao(
        Mat imagem,
        int x,
        int y,
        int largura,
        int altura
    )
    {
        if (imagem.Empty())
        {
            throw new ArgumentException(
                "A imagem recebida está vazia."
            );
        }

        // Verifica se a região está dentro dos limites da imagem
        if (
            x < 0 ||
            y < 0 ||
            largura <= 0 ||
            altura <= 0 ||
            x + largura > imagem.Width ||
            y + altura > imagem.Height
        )
        {
            throw new ArgumentException(
                "A região de recorte está fora dos limites da imagem."
            );
        }

        // Define a região de recorte utilizando o Rect do OpenCvSharp
        OpenCvSharp.Rect regiao = new OpenCvSharp.Rect(
            x,
            y,
            largura,
            altura
        );

        // Recorta a região e cria uma cópia independente
        using Mat recorte = imagem.SubMat(regiao);

        return recorte.Clone();
    }

    // Mantém o método antigo para compatibilidade
    public Mat RecortarNomeAutomaticamente(Mat regiaoBuscaNome)
    {
        if (regiaoBuscaNome.Empty())
        {
            throw new ArgumentException(
                "A região de busca do nome está vazia."
            );
        }

        // Detecta a última linha presente no campo
        return ExtrairUltimaLinha(regiaoBuscaNome);
    }

    // Reconhece o número de registro da CNH
    public string ReconhecerNumeroRegistro(Mat imagem) =>
        LerNumeroRegistroComConfianca(imagem).Valor;

    public LeituraCampoOCR LerNumeroRegistroComConfianca(Mat imagem)
    {
        LeituraCampoOCR melhor = new("", 0);
        foreach (var tentativa in ObterTentativasRegistroOtsu(imagem)
            .Concat(ObterTentativas(imagem, removerRotulo: true))
            .Concat(ObterTentativasValorIsolado(imagem))
            .Concat(ObterTentativasTextoVermelho(imagem))
            .Concat(ObterRegistroIsolado(imagem)))
        {
            using (tentativa)
            {
                foreach (var modo in new[]
                {
                    TesseractOCR.Enums.PageSegMode.SingleLine,
                    TesseractOCR.Enums.PageSegMode.RawLine,
                    TesseractOCR.Enums.PageSegMode.SingleWord
                })
                {
                    var leitura = ReconhecerTextoComConfianca(
                        tentativa, "0123456789", modo);
                    string digitos = Regex.Replace(leitura.Texto, @"\D", "");
                    Console.WriteLine($"Registro candidato ({modo}): " +
                        $"{digitos.Length} dígitos | confiança: {leitura.Confianca:F2}");

                    if (digitos.Length == 11 && leitura.Confianca >= 0.01f &&
                        (melhor.Valor.Length == 0 || leitura.Confianca > melhor.Confianca))
                        melhor = new(digitos, leitura.Confianca);
                }
            }
        }
        return melhor;
    }

    public string ReconhecerValidade(Mat imagem) => LerValidadeComConfianca(imagem).Valor;

    public LeituraCampoOCR LerValidadeComConfianca(Mat imagem) =>
        LerDataComConfianca(imagem, permitirFuturo: true);

    public string ReconhecerCategoria(Mat imagem) => LerCategoriaComConfianca(imagem).Valor;

    public LeituraCampoOCR LerCategoriaComConfianca(Mat imagem)
    {
        string[] categorias = { "ACC", "AB", "AC", "AD", "AE", "A", "B", "C", "D", "E" };
        LeituraCampoOCR melhor = new("", 0);
        foreach (var tentativa in ObterTentativas(imagem))
        {
            using (tentativa)
            {
                var leitura = ReconhecerTextoComConfianca(tentativa, "ABCDE");
                string texto = Regex.Replace(leitura.Texto.ToUpperInvariant(), @"[^A-Z]", "");
                // A classificação final será validada no DOC-5.
                foreach (string categoria in categorias)
                {
                    if (!texto.Contains(categoria, StringComparison.Ordinal))
                        continue;
                    if (melhor.Valor.Length == 0 || leitura.Confianca > melhor.Confianca)
                        melhor = new(categoria, leitura.Confianca);
                    break;
                }
            }
        }
        return melhor;
    }

    private LeituraCampoOCR LerDataComConfianca(Mat imagem, bool permitirFuturo)
    {
        LeituraCampoOCR melhor = new("", 0);
        // DOC-4: testa primeiro Otsu no recorte original, como no registro.
        // As tentativas anteriores permanecem para comparação.
        foreach (var tentativa in ObterTentativasDataLinhaIsolada(imagem)
            .Concat(ObterTentativasDataOtsu(imagem))
            .Concat(ObterTentativas(imagem, removerRotulo: true))
            .Concat(ObterTentativasValorIsolado(imagem))
            .Concat(permitirFuturo ? ObterTentativasTextoVermelho(imagem) : Enumerable.Empty<Mat>()))
        {
            using (tentativa)
            {
                foreach (var modo in new[]
                {
                    TesseractOCR.Enums.PageSegMode.SingleLine,
                    TesseractOCR.Enums.PageSegMode.RawLine,
                    TesseractOCR.Enums.PageSegMode.SingleWord
                })
                {
                    var leitura = ReconhecerTextoComConfianca(
                        tentativa, "0123456789/-.", modo);
                    string numeros = Regex.Replace(leitura.Texto, @"\D", "");
                    Console.WriteLine($"Data candidata ({modo}): " +
                        $"'{leitura.Texto}' | {numeros.Length} dígitos | " +
                        $"confiança: {leitura.Confianca:F2}");

                    if (numeros.Length != 8)
                        continue;

                    string dataTexto =
                        $"{numeros[..2]}/{numeros.Substring(2, 2)}/{numeros.Substring(4, 4)}";
                    if (!DateTime.TryParseExact(dataTexto, "dd/MM/yyyy",
                        CultureInfo.InvariantCulture, DateTimeStyles.None, out var data))
                        continue;
                    if (!permitirFuturo && data.Date > DateTime.Today)
                        continue;

                    if (melhor.Valor.Length == 0 || leitura.Confianca > melhor.Confianca)
                        melhor = new(data.ToString("yyyy-MM-dd"), leitura.Confianca);
                }
            }
        }
        // DOC-4: leitura complementar de dia, mês e ano separadamente.
        // Se o resultado completo já tiver confiança maior, ele é preservado.
        LeituraCampoOCR segmentos = LerDataPorSegmentos(imagem, permitirFuturo);
        if (segmentos.Valor.Length > 0 &&
            (melhor.Valor.Length == 0 || segmentos.Confianca > melhor.Confianca))
        {
            melhor = segmentos;
        }

        return melhor;
    }

    // DOC-4: tenta reconhecer os três grupos de uma data separadamente.
    // Os cortes são hipóteses de segmentação, nunca valores presumidos.
    // Uma data só é retornada com os oito dígitos efetivamente reconhecidos.
    private LeituraCampoOCR LerDataPorSegmentos(Mat imagem, bool permitirFuturo)
    {
        if (imagem.Empty())
            return new LeituraCampoOCR("", 0);

        using Mat cinza = ConverterParaCinza(imagem);
        using Mat binaria = new Mat();
        Cv2.Threshold(cinza, binaria, 0, 255,
            ThresholdTypes.Binary | ThresholdTypes.Otsu);

        LeituraCampoOCR melhor = new("", 0);
        int alturaOriginal = binaria.Height;
        int larguraOriginal = binaria.Width;

        // A primeira alternativa preserva a região inteira.
        // A segunda tenta eliminar o rótulo impresso acima da data.
        foreach (double inicioRelativo in new[] { 0.0, 0.25 })
        {
            int inicioY = (int)Math.Round(alturaOriginal * inicioRelativo);
            int altura = alturaOriginal - inicioY;
            if (altura < 12)
                continue;

            using Mat faixa = RecortarRegiao(binaria, 0, inicioY,
                larguraOriginal, altura);

            // Variações pequenas das posições esperadas dos grupos DD/MM/AAAA.
            // Caso o texto não ocupe a largura prevista, a tentativa falhará
            // sem completar nem adivinhar números ausentes.
            foreach (var divisao in new[]
            {
                (primeira: 0.23, segunda: 0.43),
                (primeira: 0.25, segunda: 0.46),
                (primeira: 0.21, segunda: 0.41)
            })
            {
                int x1 = (int)Math.Round(larguraOriginal * divisao.primeira);
                int x2 = (int)Math.Round(larguraOriginal * divisao.segunda);
                if (x1 < 8 || x2 - x1 < 8 || larguraOriginal - x2 < 8)
                    continue;

                string[] partes = new string[3];
                float[] confiancas = new float[3];
                int[] inicios = { 0, x1, x2 };
                int[] fins = { x1, x2, larguraOriginal };
                int[] quantidadesEsperadas = { 2, 2, 4 };
                bool completa = true;

                for (int i = 0; i < 3; i++)
                {
                    using Mat segmento = RecortarRegiao(faixa,
                        inicios[i], 0, fins[i] - inicios[i], faixa.Height);
                    using Mat ampliado = new Mat();
                    Cv2.Resize(segmento, ampliado,
                        new OpenCvSharp.Size(segmento.Width * 3, segmento.Height * 3),
                        interpolation: InterpolationFlags.Nearest);
                    using Mat comMargem = new Mat();
                    Cv2.CopyMakeBorder(ampliado, comMargem,
                        15, 15, 15, 15, BorderTypes.Constant, Scalar.White);

                    var leitura = ReconhecerTextoComConfianca(comMargem,
                        "0123456789", TesseractOCR.Enums.PageSegMode.SingleWord);
                    string digitos = Regex.Replace(leitura.Texto, @"\D", "");
                    partes[i] = digitos;
                    confiancas[i] = leitura.Confianca;

                    if (digitos.Length != quantidadesEsperadas[i] ||
                        leitura.Confianca < 0.45f)
                    {
                        completa = false;
                        break;
                    }
                }

                if (!completa)
                    continue;

                string candidata = $"{partes[0]}/{partes[1]}/{partes[2]}";
                if (!DateTime.TryParseExact(candidata, "dd/MM/yyyy",
                    CultureInfo.InvariantCulture, DateTimeStyles.None,
                    out DateTime data))
                    continue;

                if (!permitirFuturo && data.Date > DateTime.Today)
                    continue;

                float confianca = confiancas.Min();
                if (melhor.Valor.Length == 0 || confianca > melhor.Confianca)
                    melhor = new LeituraCampoOCR(
                        data.ToString("yyyy-MM-dd"), confianca);
            }
        }

        Console.WriteLine($"DOC-4 data por segmentos: " +
            $"{(melhor.Valor.Length == 0 ? "sem leitura confiável" : "leitura candidata encontrada")}" +
            $" | confiança: {melhor.Confianca:F2}");
        return melhor;
    }

    // Cria diferentes preparações do MESMO recorte, sem usar CLAHE.
    // É importante não sobrescrever a imagem original utilizada no alinhamento.
    
    // Cria diferentes versões do recorte para tentar melhorar o OCR
    private IEnumerable<Mat> ObterTentativas(
        Mat imagem,
        bool removerRotulo = false)
    {
        // Converte para escala de cinza
        using Mat cinza = ConverterParaCinza(imagem);

        // Preserva a imagem completa como primeira tentativa
        yield return cinza.Clone();

        // Define margens internas para evitar bordas da caixa
        int margemX = Math.Max(1, (int)(cinza.Width * 0.03));

        // Preserva quase toda a altura dos caracteres
int margemSuperior = Math.Max(
    1,
    (int)(cinza.Height * 0.03)
);

        int margemInferior = Math.Max(
            1,
            (int)(cinza.Height * 0.03)
        );

        int largura = cinza.Width - 2 * margemX;
        int altura = cinza.Height -
            margemSuperior - margemInferior;

        // Recorta somente a parte interna do campo
        using Mat areaTexto = largura > 0 && altura > 0
            ? RecortarRegiao(
                cinza,
                margemX,
                margemSuperior,
                largura,
                altura
            )
            : cinza.Clone();

        // Testa o recorte interno sem filtros adicionais
        yield return areaTexto.Clone();

        // Testa duas escalas de ampliação
        foreach (int escala in new[] { 2, 3 })
        {
            using Mat ampliada = new Mat();

            Cv2.Resize(
                areaTexto,
                ampliada,
                new OpenCvSharp.Size(
                    areaTexto.Width * escala,
                    areaTexto.Height * escala
                ),
                interpolation: InterpolationFlags.Cubic
            );

            // Acrescenta margem branca ao redor dos caracteres
            using Mat comMargem = new Mat();

            Cv2.CopyMakeBorder(
                ampliada,
                comMargem,
                15,
                15,
                15,
                15,
                BorderTypes.Constant,
                Scalar.White
            );

            // Tentativa com imagem ampliada
            yield return comMargem.Clone();

            // Tentativa com binarização Otsu
            using Mat binaria = new Mat();

            Cv2.Threshold(
                comMargem,
                binaria,
                0,
                255,
                ThresholdTypes.Binary | ThresholdTypes.Otsu
            );

            yield return binaria.Clone();

            // Tentativa com binarização adaptativa
            using Mat adaptativa = new Mat();

            Cv2.AdaptiveThreshold(
                comMargem,
                adaptativa,
                255,
                AdaptiveThresholdTypes.GaussianC,
                ThresholdTypes.Binary,
                31,
                11
            );

            yield return adaptativa.Clone();
        }
    }


    

    // DOC-4: remove o rótulo superior, preservando a linha onde fica o valor.
    // Mantém também as tentativas anteriores: este corte não é usado sozinho.
    private IEnumerable<Mat> ObterTentativasValorIsolado(Mat imagem)
    {
        using Mat cinza = ConverterParaCinza(imagem);

        // O valor ocupa a parte inferior das caixas atuais do LayoutCNH.
        // Começamos com cortes conservadores para não perder o topo dos dígitos.
        foreach (double fracaoSuperior in new[] { 0.22, 0.32 })
        {
            int y = (int)Math.Round(cinza.Height * fracaoSuperior);
            int x = Math.Max(0, (int)Math.Round(cinza.Width * 0.015));
            int largura = cinza.Width - 2 * x;
            int altura = cinza.Height - y;
            if (largura < 10 || altura < 10)
                continue;

            using Mat texto = RecortarRegiao(cinza, x, y, largura, altura);
            using Mat ampliada = new Mat();
            Cv2.Resize(texto, ampliada,
                new OpenCvSharp.Size(texto.Width * 3, texto.Height * 3),
                interpolation: InterpolationFlags.Cubic);

            using Mat margem = new Mat();
            Cv2.CopyMakeBorder(ampliada, margem, 20, 20, 20, 20,
                BorderTypes.Constant, Scalar.White);
            yield return margem.Clone();

            // A binarização é uma alternativa, não substitui os tons originais.
            using Mat otsu = new Mat();
            Cv2.Threshold(margem, otsu, 0, 255,
                ThresholdTypes.Binary | ThresholdTypes.Otsu);
            yield return otsu.Clone();
        }
    }

    // Produz tentativas adicionais para os campos impressos em vermelho.
    // A intensidade vermelha é comparada aos canais verde e azul para
    // reduzir a interferência das linhas verdes do fundo da CNH.
    private IEnumerable<Mat> ObterTentativasTextoVermelho(Mat imagem)
    {
        // Se o recorte já estiver em escala de cinza, não há cor para separar.
        if (imagem.Empty() || imagem.Channels() < 3)
            yield break;

        using Mat bgr = new Mat();
        if (imagem.Channels() == 4)
            Cv2.CvtColor(imagem, bgr, ColorConversionCodes.BGRA2BGR);
        else
            imagem.CopyTo(bgr);

        using Mat azul = new Mat();
        using Mat verde = new Mat();
        using Mat vermelho = new Mat();
        using Mat maiorFundo = new Mat();
        using Mat excessoVermelho = new Mat();

        Cv2.ExtractChannel(bgr, azul, 0);
        Cv2.ExtractChannel(bgr, verde, 1);
        Cv2.ExtractChannel(bgr, vermelho, 2);
        Cv2.Max(azul, verde, maiorFundo);
        Cv2.Subtract(vermelho, maiorFundo, excessoVermelho);

        foreach (int limite in new[] { 15, 25 })
        {
            // Caracteres avermelhados ficam pretos; o fundo fica branco.
            using Mat mascara = new Mat();
            Cv2.Threshold(excessoVermelho, mascara, limite, 255,
                ThresholdTypes.BinaryInv);

            // O rótulo fica acima do valor; mantém as duas versões para
            // reduzir o risco de cortar o primeiro traço dos números.
            foreach (double fracaoSuperior in new[] { 0.0, 0.25 })
            {
                int y = (int)Math.Round(mascara.Height * fracaoSuperior);
                using Mat texto = RecortarRegiao(
                    mascara, 0, y, mascara.Width, mascara.Height - y);

                using Mat ampliada = new Mat();
                Cv2.Resize(texto, ampliada,
                    new OpenCvSharp.Size(texto.Width * 3, texto.Height * 3),
                    interpolation: InterpolationFlags.Cubic);

                using Mat comMargem = new Mat();
                Cv2.CopyMakeBorder(ampliada, comMargem,
                    24, 24, 24, 24, BorderTypes.Constant, Scalar.White);
                yield return comMargem.Clone();
            }
        }
    }


    // DOC-4: separa a linha do valor da linha do rótulo usando o espaço
    // horizontal real entre elas, sem cortar uma fração fixa da imagem.
    // Mantém as tentativas antigas caso não exista separação confiável.
    private IEnumerable<Mat> ObterTentativasDataLinhaIsolada(Mat imagem)
    {
        if (imagem.Empty())
            yield break;

        using Mat cinza = ConverterParaCinza(imagem);
        using Mat mascara = new Mat();
        Cv2.Threshold(cinza, mascara, 0, 255,
            ThresholdTypes.BinaryInv | ThresholdTypes.Otsu);

        int largura = mascara.Width;
        int altura = mascara.Height;
        int limitePixels = Math.Max(2, (int)Math.Ceiling(largura * 0.015));
        int[] pixelsPorLinha = new int[altura];

        // Conta os pixels escuros por linha uma vez (sem chamadas P/Invoke
        // repetidas para consultar a altura dentro dos laços).
        using Mat projecao = new Mat();
        Cv2.Reduce(mascara, projecao, ReduceDimension.Column,
            ReduceTypes.Sum, MatType.CV_32S);
        for (int y = 0; y < altura; y++)
            pixelsPorLinha[y] = projecao.At<int>(y, 0) / 255;

        // Procura a maior faixa vazia ENTRE duas linhas de conteúdo.
        // Isso evita confundir a margem superior ou inferior com o separador.
        int melhorFim = -1;
        int maiorEspaco = 0;
        int yAtual = 0;
        while (yAtual < altura)
        {
            if (pixelsPorLinha[yAtual] >= limitePixels)
            {
                yAtual++;
                continue;
            }

            int inicioEspaco = yAtual;
            while (yAtual < altura && pixelsPorLinha[yAtual] < limitePixels)
                yAtual++;

            int tamanhoEspaco = yAtual - inicioEspaco;
            bool existeRotuloAcima = inicioEspaco >= 3;
            bool existeValorAbaixo = altura - yAtual >= Math.Max(10, altura / 5);

            if (existeRotuloAcima && existeValorAbaixo &&
                tamanhoEspaco >= Math.Max(4, altura / 12) &&
                tamanhoEspaco > maiorEspaco)
            {
                maiorEspaco = tamanhoEspaco;
                melhorFim = yAtual;
            }
        }

        if (melhorFim < 0)
            yield break;

        // Inclui uma margem acima do valor, sem recuperar o rótulo.
        int yInicio = Math.Max(0, melhorFim - 3);
        int alturaValor = altura - yInicio;
        if (alturaValor < 10)
            yield break;

        using Mat faixaCinza = RecortarRegiao(cinza, 0, yInicio,
            largura, alturaValor);
        using Mat faixaOtsu = new Mat();
        Cv2.Threshold(faixaCinza, faixaOtsu, 0, 255,
            ThresholdTypes.Binary | ThresholdTypes.Otsu);

        // Mantém a comparação entre pixels originais e versão binarizada.
        foreach (Mat fonte in new[] { faixaCinza, faixaOtsu })
        {
            using Mat ampliada = new Mat();
            Cv2.Resize(fonte, ampliada,
                new OpenCvSharp.Size(fonte.Width * 3, fonte.Height * 3),
                interpolation: fonte == faixaOtsu
                    ? InterpolationFlags.Nearest
                    : InterpolationFlags.Cubic);

            using Mat comMargem = new Mat();
            Cv2.CopyMakeBorder(ampliada, comMargem,
                20, 20, 20, 20, BorderTypes.Constant, Scalar.White);
            yield return comMargem.Clone();
        }
    }

    // DOC-4: testa datas com Otsu antes de qualquer ampliação.
    // Funciona como alternativa; não altera o recorte nem inventa dígitos.
    private IEnumerable<Mat> ObterTentativasDataOtsu(Mat imagem)
    {
        if (imagem.Empty())
            yield break;

        using Mat cinza = ConverterParaCinza(imagem);
        using Mat binaria = new Mat();

        // A binarização acontece na resolução original do campo
        Cv2.Threshold(
            cinza,
            binaria,
            0,
            255,
            ThresholdTypes.Binary | ThresholdTypes.Otsu
        );

        // Compara o recorte completo e o valor sem parte do rótulo superior.
        // A primeira tentativa preserva todos os caracteres.
        foreach (int inicioY in new[] { 0, (int)Math.Round(binaria.Height * 0.25) })
        {
            int altura = binaria.Height - inicioY;
            if (altura < 10)
                continue;

            using Mat faixa = RecortarRegiao(
                binaria, 0, inicioY, binaria.Width, altura
            );

            using Mat ampliada = new Mat();
            Cv2.Resize(
                faixa,
                ampliada,
                new OpenCvSharp.Size(faixa.Width * 3, faixa.Height * 3),
                interpolation: InterpolationFlags.Nearest
            );

            using Mat comMargem = new Mat();
            Cv2.CopyMakeBorder(
                ampliada,
                comMargem,
                20, 20, 20, 20,
                BorderTypes.Constant,
                Scalar.White
            );

            yield return comMargem.Clone();
        }
    }

    // DOC-4: aplica Otsu diretamente sobre o recorte, ANTES da ampliação.
    // No teste isolado, essa ordem de operações preservou melhor os dígitos.
    // Mantém o recorte completo e uma alternativa sem a faixa superior.
    private IEnumerable<Mat> ObterTentativasRegistroOtsu(Mat imagem)
    {
        if (imagem.Empty())
            yield break;

        using Mat cinza = ConverterParaCinza(imagem);

        // Binariza na resolução original, antes de qualquer interpolação
        using Mat binaria = new Mat();
        Cv2.Threshold(
            cinza,
            binaria,
            0,
            255,
            ThresholdTypes.Binary | ThresholdTypes.Otsu
        );

        foreach (int inicioY in new[] { 0, (int)Math.Round(binaria.Height * 0.34) })
        {
            int altura = binaria.Height - inicioY;
            if (altura < 10)
                continue;

            using Mat faixa = RecortarRegiao(
                binaria, 0, inicioY, binaria.Width, altura
            );

            // A máscara já é binária: Nearest evita gerar tons artificiais
            using Mat ampliada = new Mat();
            Cv2.Resize(
                faixa,
                ampliada,
                new OpenCvSharp.Size(faixa.Width * 3, faixa.Height * 3),
                interpolation: InterpolationFlags.Nearest
            );

            using Mat comMargem = new Mat();
            Cv2.CopyMakeBorder(
                ampliada, comMargem,
                20, 20, 20, 20,
                BorderTypes.Constant, Scalar.White
            );

            yield return comMargem.Clone();
        }
    }

    // DOC-4: localiza automaticamente a linha de caracteres vermelhos
    private IEnumerable<Mat> ObterRegistroIsolado(Mat imagem)
    {
        // Esse processamento precisa da imagem colorida
        if (imagem.Empty() || imagem.Channels() != 3)
            yield break;

        using Mat azul = new Mat();
        using Mat verde = new Mat();
        using Mat vermelho = new Mat();
        using Mat fundo = new Mat();
        using Mat excessoVermelho = new Mat();
        using Mat mascara = new Mat();

        // Separa os canais BGR
        Cv2.ExtractChannel(imagem, azul, 0);
        Cv2.ExtractChannel(imagem, verde, 1);
        Cv2.ExtractChannel(imagem, vermelho, 2);

        // Destaca pixels com predominância de vermelho
        Cv2.Max(azul, verde, fundo);
        Cv2.Subtract(vermelho, fundo, excessoVermelho);

        Cv2.Threshold(
            excessoVermelho,
            mascara,
            15,
            255,
            ThresholdTypes.Binary
        );

        // Conta os pixels vermelhos de cada linha
        using Mat projecao = new Mat();

        Cv2.Reduce(
            mascara,
            projecao,
            ReduceDimension.Column,
            ReduceTypes.Sum,
            MatType.CV_32S
        );

        int linhaMaisForte = -1;
        int maiorQuantidade = 0;

        for (int y = 0; y < mascara.Height; y++)
        {
            int quantidade = projecao.At<int>(y, 0) / 255;

            if (quantidade > maiorQuantidade)
            {
                maiorQuantidade = quantidade;
                linhaMaisForte = y;
            }
        }

        // Ignora regiões sem caracteres vermelhos suficientes
        int minimoPixels = Math.Max(3, mascara.Width / 25);

        if (linhaMaisForte < 0 ||
            maiorQuantidade < minimoPixels)
        {
            yield break;
        }

        // Expande a faixa a partir da linha mais forte
        int inicio = linhaMaisForte;
        int fim = linhaMaisForte;

        while (inicio > 0 &&
               projecao.At<int>(inicio - 1, 0) / 255 >= minimoPixels)
        {
            inicio--;
        }

        while (fim < mascara.Height - 1 &&
               projecao.At<int>(fim + 1, 0) / 255 >= minimoPixels)
        {
            fim++;
        }

        // Acrescenta pequena margem aos caracteres
        inicio = Math.Max(0, inicio - 5);
        fim = Math.Min(mascara.Height - 1, fim + 5);

        int altura = fim - inicio + 1;

        if (altura < 10)
            yield break;

        // Recorta apenas a faixa detectada
        using Mat faixa = RecortarRegiao(
            mascara,
            0,
            inicio,
            mascara.Width,
            altura
        );

        // Inverte para letras pretas sobre fundo branco
        using Mat invertida = new Mat();

        Cv2.BitwiseNot(faixa, invertida);

        // Amplia mantendo os pixels da máscara
        using Mat ampliada = new Mat();

        Cv2.Resize(
            invertida,
            ampliada,
            new OpenCvSharp.Size(
                invertida.Width * 3,
                invertida.Height * 3
            ),
            interpolation: InterpolationFlags.Nearest
        );

        // Cria uma borda branca para o Tesseract
        using Mat comMargem = new Mat();

        Cv2.CopyMakeBorder(
            ampliada,
            comMargem,
            20,
            20,
            20,
            20,
            BorderTypes.Constant,
            Scalar.White
        );

        yield return comMargem.Clone();
    }


    public void Dispose()
    {
        mecanismoOCR.Dispose();
    }
}
