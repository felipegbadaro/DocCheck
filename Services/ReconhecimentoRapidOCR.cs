using OpenCvSharp;
using RapidOcrNet;
using SkiaSharp;
using System.Globalization;
using System.Text.RegularExpressions;

namespace ValidacaoCNH.Services;

// DOC-4: motor OCR alternativo. Mantém o Tesseract para fallback.
public sealed class ReconhecimentoRapidOCR : IDisposable
{
    private readonly object bloqueio = new();
    private RapidOcr? motor;

    // Carrega os modelos uma única vez, sob demanda.
    private void Inicializar()
    {
        if (motor != null) return;

        string pasta = Path.Combine(AppContext.BaseDirectory, "models", "v5");
        string det = Path.Combine(pasta, "ch_PP-OCRv5_mobile_det.onnx");
        string cls = Path.Combine(pasta, "ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx");
        string rec = Path.Combine(pasta, "latin_PP-OCRv5_rec_mobile_infer.onnx");
        string dict = Path.Combine(pasta, "ppocrv5_latin_dict.txt");

        foreach (string arquivo in new[] { det, cls, rec, dict })
            if (!File.Exists(arquivo))
                throw new FileNotFoundException("Modelo RapidOCR ausente", arquivo);

        var novo = new RapidOcr();
        try
        {
            novo.InitModels(detPath: det, clsPath: cls, recPath: rec, keysPath: dict);
            motor = novo;
        }
        catch
        {
            novo.Dispose();
            throw;
        }
    }

    // Reconhece diretamente o recorte Mat, sem gravar dados pessoais em arquivos temporários.
    public LeituraCampoOCR LerTexto(Mat imagem)
    {
        if (imagem.Empty()) return new("", 0f);
        if (!Cv2.ImEncode(".png", imagem, out byte[] bytes))
            return new("", 0f);

        using SKBitmap? bitmap = SKBitmap.Decode(bytes);
        if (bitmap == null) return new("", 0f);

        lock (bloqueio)
        {
            Inicializar();
            var resultado = motor!.Detect(bitmap, RapidOcrOptions.Default);
            string texto = resultado.StrRes?.Trim() ?? "";
            var scores = resultado.TextBlocks
                .Where(bloco => bloco.CharScores != null)
                .SelectMany(bloco => bloco.CharScores!)
                .ToArray();
            float confianca = scores.Length == 0
                ? 0f
                : (float)Math.Clamp(scores.Average(), 0.0, 1.0);
            return new(texto, confianca);
        }
    }

    // Nome: não corrigir letras por suposição; limpar somente caracteres estranhos.
    public static LeituraCampoOCR EscolherNome(LeituraCampoOCR tesseract, LeituraCampoOCR rapid)
    {
        string nome = Regex.Replace(rapid.Valor.ToUpperInvariant(), @"[^\p{L}\s]", " ");
        nome = Regex.Replace(nome, @"\s+", " ").Trim();
        if (nome.Length >= 8 && nome.Split(' ', StringSplitOptions.RemoveEmptyEntries).Length >= 2
            && rapid.Confianca >= 0.65f)
            return new(nome, rapid.Confianca);
        return tesseract;
    }

    // CPF: só promover o novo OCR se o CPF passar nos dígitos verificadores.
    public static LeituraCampoOCR EscolherCpf(LeituraCampoOCR tesseract, LeituraCampoOCR rapid)
    {
        string cpf = Regex.Replace(rapid.Valor, @"\D", "");
        return ValidarCpf(cpf) && rapid.Confianca >= 0.50f
            ? new(cpf, rapid.Confianca)
            : tesseract;
    }

    // Datas: exige 8 dígitos, calendário válido e não inventa caracteres ausentes.
    public static LeituraCampoOCR EscolherData(LeituraCampoOCR tesseract,
        LeituraCampoOCR rapid, bool nascimento)
    {
        string texto = rapid.Valor.Trim();
        // Aceita datas com separadores usuais ou oito dígitos contínuos.
        if (!Regex.IsMatch(texto, @"^\d{2}[/.-]\d{2}[/.-]\d{4}$") &&
            !Regex.IsMatch(texto, @"^\d{8}$"))
            return tesseract;

        string digitos = Regex.Replace(texto, @"\D", "");
        string entrada = $"{digitos[..2]}/{digitos.Substring(2, 2)}/{digitos.Substring(4, 4)}";
        if (!DateTime.TryParseExact(entrada, "dd/MM/yyyy", CultureInfo.InvariantCulture,
                DateTimeStyles.None, out DateTime data)) return tesseract;
        if (nascimento && data.Date >= DateTime.Today) return tesseract;
        if (rapid.Confianca < 0.50f) return tesseract;
        return new(data.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture), rapid.Confianca);
    }


    // DOC-4: tenta reconhecer uma data com diferentes versões do recorte.
    // Não altera nem adivinha dígitos reconhecidos.
    
    // DOC-4: tenta reconhecer uma data com diferentes versões do recorte.
    // Não altera nem adivinha dígitos reconhecidos.
    public LeituraCampoOCR LerDataComTentativas(Mat imagem)
    {
        if (imagem.Empty())
            return new("", 0f);

        LeituraCampoOCR melhor = new("", 0f);

        using Mat cinza = new Mat();

        // Converte a imagem para escala de cinza
        if (imagem.Channels() == 3)
            Cv2.CvtColor(imagem, cinza, ColorConversionCodes.BGR2GRAY);
        else if (imagem.Channels() == 4)
            Cv2.CvtColor(imagem, cinza, ColorConversionCodes.BGRA2GRAY);
        else
            imagem.CopyTo(cinza);

        using Mat otsu = new Mat();

        // Aplica Otsu diretamente à imagem original
        Cv2.Threshold(
            cinza,
            otsu,
            0,
            255,
            ThresholdTypes.Binary | ThresholdTypes.Otsu
        );

        using Mat ampliada = new Mat();

        // Amplia a imagem colorida original em 3 vezes
        // preservando as informações de cor
        Cv2.Resize(
            imagem,
            ampliada,
            new OpenCvSharp.Size(
                imagem.Width * 3,
                imagem.Height * 3
            ),
            interpolation: InterpolationFlags.Cubic
        );

        // Testa três versões da mesma imagem
        var tentativas = new[]
        {
            (Nome: "Original", Imagem: imagem),
            (Nome: "Otsu", Imagem: otsu),
            (Nome: "Ampliada 3x", Imagem: ampliada)
        };

        foreach (var tentativa in tentativas)
        {
            var leitura = LerTexto(tentativa.Imagem);
            string texto = leitura.Valor.Trim();

            // DOC-4: registra o resultado de cada tentativa
            Console.WriteLine(
                $"RapidOCR data | " +
                $"Versão: {tentativa.Nome} | " +
                $"Texto: '{texto}' | " +
                $"Confiança: {leitura.Confianca:F2}"
            );

            // Aceita apenas datas completas
            bool formatoValido =
                Regex.IsMatch(texto, @"^\d{2}[/.-]\d{2}[/.-]\d{4}$") ||
                Regex.IsMatch(texto, @"^\d{8}$");

            if (!formatoValido)
                continue;

            // Verifica se os números formam uma data real
            string digitos = Regex.Replace(texto, @"\D", "");

            string dataTexto =
                $"{digitos[..2]}/{digitos.Substring(2, 2)}/{digitos.Substring(4, 4)}";

            if (!DateTime.TryParseExact(
                dataTexto,
                "dd/MM/yyyy",
                CultureInfo.InvariantCulture,
                DateTimeStyles.None,
                out _))
            {
                continue;
            }

            // Mantém apenas a melhor leitura válida
            if (leitura.Confianca >= 0.50f &&
                leitura.Confianca > melhor.Confianca)
            {
                melhor = leitura;
            }
        }

        // DOC-4: tenta leitura segmentada caso as versões anteriores falhem
if (string.IsNullOrWhiteSpace(melhor.Valor))
{
    var segmentada = LerValidadePorSegmentos(imagem);

    if (!string.IsNullOrWhiteSpace(segmentada.Valor))
        melhor = segmentada;
}

        return melhor;
    }



    public static LeituraCampoOCR EscolherCategoria(LeituraCampoOCR tesseract, LeituraCampoOCR rapid)
    {
        string categoria = Regex.Replace(rapid.Valor.ToUpperInvariant(), @"\s+", "");
        string[] permitidas = { "ACC", "A", "B", "C", "D", "E", "AB", "AC", "AD", "AE" };
        return permitidas.Contains(categoria) && rapid.Confianca >= 0.50f
            ? new(categoria, rapid.Confianca)
            : tesseract;
    }

    private static bool ValidarCpf(string cpf)
    {
        if (cpf.Length != 11 || !cpf.All(char.IsAsciiDigit) || cpf.All(c => c == cpf[0]))
            return false;
        for (int tamanho = 9; tamanho <= 10; tamanho++)
        {
            int soma = 0;
            for (int i = 0; i < tamanho; i++)
                soma += (cpf[i] - '0') * (tamanho + 1 - i);
            int digito = soma * 10 % 11;
            if (digito == 10) digito = 0;
            if (digito != cpf[tamanho] - '0') return false;
        }
        return true;
    }



    // DOC-4: reconhece a validade dividindo seus caracteres em dia, mês e ano.
    // Não remove, substitui ou inventa dígitos.
    
    // DOC-4: tenta separar dia, mês e ano pelos espaços entre caracteres.
    // Não exige uma quantidade fixa de grupos.
    public LeituraCampoOCR LerValidadePorSegmentos(Mat imagem)
    {
        if (imagem.Empty() || imagem.Width < 80 || imagem.Height < 20)
            return new("", 0f);

        // Ignora a região superior, onde fica o rótulo do campo.
        int y = (int)(imagem.Height * 0.45);
        int altura = imagem.Height - y;

        using Mat faixa = imagem.SubMat(
            new OpenCvSharp.Rect(0, y, imagem.Width, altura)
        );

        using Mat cinza = new Mat();

        if (faixa.Channels() == 3)
            Cv2.CvtColor(faixa, cinza, ColorConversionCodes.BGR2GRAY);
        else if (faixa.Channels() == 4)
            Cv2.CvtColor(faixa, cinza, ColorConversionCodes.BGRA2GRAY);
        else
            faixa.CopyTo(cinza);

        using Mat mascara = new Mat();

        // Identifica pixels escuros para localizar espaços entre caracteres.
        Cv2.Threshold(
            cinza, mascara, 95, 255, ThresholdTypes.BinaryInv
        );

        using Mat projecao = new Mat();

        Cv2.Reduce(
            mascara,
            projecao,
            ReduceDimension.Row,
            ReduceTypes.Sum,
            MatType.CV_32S
        );

        int largura = faixa.Width;
        int[] pixels = new int[largura];

        for (int x = 0; x < largura; x++)
            pixels[x] = projecao.At<int>(0, x) / 255;

        // Encontra a extensão horizontal aproximada dos caracteres.
        int minimoPixels = Math.Max(3, altura / 10);

        int esquerda = Array.FindIndex(
            pixels, quantidade => quantidade >= minimoPixels
        );

        int direita = Array.FindLastIndex(
            pixels, quantidade => quantidade >= minimoPixels
        );

        if (esquerda < 0 || direita <= esquerda)
            return new("", 0f);

        int larguraTexto = direita - esquerda + 1;

        // Procura o espaço mais próximo da divisão estimada.
        int EncontrarEspaco(double proporcao)
        {
            int centro = esquerda + (int)(larguraTexto * proporcao);
            int raio = Math.Max(3, larguraTexto / 18);

            int inicio = Math.Max(esquerda + 1, centro - raio);
            int fim = Math.Min(direita - 1, centro + raio);

            int melhorX = centro;
            int menorQuantidade = int.MaxValue;

            for (int x = inicio; x <= fim; x++)
            {
                if (pixels[x] < menorQuantidade)
                {
                    menorQuantidade = pixels[x];
                    melhorX = x;
                }
            }

            return melhorX;
        }

        // Testa divisões próximas às posições esperadas em DD/MM/AAAA.
        double[] divisoesDia = { 0.24, 0.30, 0.36 };
        double[] divisoesMes = { 0.46, 0.54, 0.62 };

        foreach (double posicaoDia in divisoesDia)
        {
            foreach (double posicaoMes in divisoesMes)
            {
                int corteDia = EncontrarEspaco(posicaoDia);
                int corteMes = EncontrarEspaco(posicaoMes);

                if (corteMes <= corteDia + 5)
                    continue;

                // Divide a faixa em três regiões.
                var regioes = new[]
                {
                    (Inicio: esquerda, Fim: corteDia, Digitos: 2),
                    (Inicio: corteDia + 1, Fim: corteMes, Digitos: 2),
                    (Inicio: corteMes + 1, Fim: direita + 1, Digitos: 4)
                };

                string[] partes = new string[3];
                float[] confiancas = new float[3];

                bool completa = true;

                for (int i = 0; i < regioes.Length; i++)
                {
                    var regiao = regioes[i];

                    int xInicial = Math.Max(0, regiao.Inicio);
                    int xFinal = Math.Min(largura, regiao.Fim);
                    int larguraRecorte = xFinal - xInicial;

                    if (larguraRecorte < 5)
                    {
                        completa = false;
                        break;
                    }

                    using Mat recorte = faixa.SubMat(
                        new OpenCvSharp.Rect(
                            xInicial, 0, larguraRecorte, altura
                        )
                    );

                    using Mat ampliada = new Mat();

                    // Amplia mantendo as cores originais.
                    Cv2.Resize(
                        recorte,
                        ampliada,
                        new OpenCvSharp.Size(
                            recorte.Width * 3,
                            recorte.Height * 3
                        ),
                        interpolation: InterpolationFlags.Cubic
                    );

                    using Mat comMargem = new Mat();

                    Cv2.CopyMakeBorder(
                        ampliada, comMargem,
                        20, 20, 20, 20,
                        BorderTypes.Constant,
                        Scalar.White
                    );

                    var leitura = LerTexto(comMargem);

                    string digitos = Regex.Replace(
                        leitura.Valor, @"\D", ""
                    );

                    Console.WriteLine(
                        $"RapidOCR segmento {i + 1} | " +
                        $"Texto: '{leitura.Valor}' | " +
                        $"Confiança: {leitura.Confianca:F2}"
                    );

                    // Aceita somente a quantidade esperada de dígitos.
                    if (digitos.Length != regiao.Digitos ||
                        leitura.Confianca < 0.50f)
                    {
                        completa = false;
                        break;
                    }

                    partes[i] = digitos;
                    confiancas[i] = leitura.Confianca;
                }

                if (!completa)
                    continue;

                string dataTexto =
                    $"{partes[0]}/{partes[1]}/{partes[2]}";

                // Verifica a validade da data no calendário.
                if (!DateTime.TryParseExact(
                    dataTexto,
                    "dd/MM/yyyy",
                    CultureInfo.InvariantCulture,
                    DateTimeStyles.None,
                    out _))
                {
                    continue;
                }

                Console.WriteLine(
                    $"RapidOCR validade segmentada: {dataTexto}"
                );

                return new(dataTexto, confiancas.Min());
            }
        }

        Console.WriteLine(
            "RapidOCR: nenhuma segmentação válida encontrada."
        );

        return new("", 0f);
    }



    public void Dispose()
    {
        lock (bloqueio)
        {
            motor?.Dispose();
            motor = null;
        }
    }
}
