using OpenCvSharp;
using ValidacaoCNH.Models;
using ValidacaoCNH.Services.Reconhecimento;

namespace ValidacaoCNH.Services;

public class AnalisadorDocumento
{
    private readonly PreProcessador preProcessador;
    private readonly ReconhecimentoOCR servicoOCR;
    private readonly ReconhecimentoRapidOCR rapidOCR;
    private readonly IWebHostEnvironment ambiente;
    private readonly Depurador depurador;
    private readonly ValidadorCnh validadorCnh;

    public AnalisadorDocumento(
        PreProcessador preProcessador,
        ReconhecimentoOCR servicoOCR,
        ReconhecimentoRapidOCR rapidOCR,
        IWebHostEnvironment ambiente,
        Depurador depurador,
        ValidadorCnh validadorCnh)
    {
        this.preProcessador = preProcessador;
        this.servicoOCR = servicoOCR;
        this.rapidOCR = rapidOCR;
        this.ambiente = ambiente;
        this.depurador = depurador;
        this.validadorCnh = validadorCnh;
    }

    public ResultadoAnaliseDocumento Analisar(byte[] dadosImagem)
    {
        var resultado = new ResultadoAnaliseDocumento();

        if (dadosImagem == null || dadosImagem.Length == 0)
        {
            resultado.MotivoRejeicao = "A imagem recebida está vazia.";
            resultado.Mensagem = resultado.MotivoRejeicao;
            return resultado;
        }

        // Executa o pré-processamento e preserva seus diagnósticos
        var processamento = preProcessador.Processar(dadosImagem);
        using Mat imagemProcessada = processamento.imagemProcessada;
        using Mat imagemCinza = processamento.imagemCinza;
        resultado.PerspectivaCorrigidaPeloPreProcessador = processamento.perspectivaCorrigida;


        // Calcula o contraste da imagem original
        Cv2.MeanStdDev(imagemCinza, out _, out var desvioContraste);
        resultado.NivelContraste = desvioContraste.Val0;

        // Calcula a nitidez original e a nitidez após o pré-processamento
        resultado.NitidezOriginal = CalcularNitidez(imagemCinza);
        resultado.NitidezProcessada = CalcularNitidez(imagemProcessada);

        // Carrega a imagem de referência da CNH
        string caminhoReferencia = Path.Combine(
            ambiente.WebRootPath,
            "referencias",
            "cnh_frente.png");

        using Mat imagemReferencia = Cv2.ImRead(
            caminhoReferencia,
            ImreadModes.Color);

        if (imagemReferencia.Empty())
        {
            resultado.MotivoRejeicao = "Não foi possível carregar a imagem de referência.";
            resultado.Mensagem = resultado.MotivoRejeicao;
            return resultado;
        }

        // Utiliza as coordenadas da referência, nunca da foto original
        var layoutCNH = new LayoutCNH();
        layoutCNH.ValidarDimensoes(imagemReferencia);

        // Preserva os seis recortes de referência para diagnóstico
        SalvarCamposDaReferencia(imagemReferencia, layoutCNH);

        // Prepara a referência para o ORB
        using Mat referenciaCinza = new Mat();
        Cv2.CvtColor(imagemReferencia, referenciaCinza, ColorConversionCodes.BGR2GRAY);
        using Mat referenciaSemRuido = new Mat();
        Cv2.BilateralFilter(referenciaCinza, referenciaSemRuido, 7, 50, 50);
        using Mat referenciaCLAHE = new Mat();
        using var clahe = Cv2.CreateCLAHE(
            clipLimit: 2.0,
            tileGridSize: new OpenCvSharp.Size(8, 8));
        clahe.Apply(referenciaSemRuido, referenciaCLAHE);

        // Cria uma versão com nitidez reforçada para o ORB
        using Mat imagemDesfocada = new Mat();
        using Mat imagemNitida = new Mat();
        Cv2.GaussianBlur(
            imagemProcessada,
            imagemDesfocada,
            new OpenCvSharp.Size(0, 0),
            3);
        Cv2.AddWeighted(
            imagemProcessada,
            1.5,
            imagemDesfocada,
            -0.5,
            0,
            imagemNitida);

        // Executa reconhecimento com o algoritmo existente (homografia validada)
        using var reconhecimento = new ReconhecimentoCNH();
        reconhecimento.DefinirImagemReferencia(referenciaCLAHE);
        reconhecimento.DefinirImagemDocumento(imagemNitida);
        reconhecimento.DetectarPontosEDescritores();
        reconhecimento.CompararDescritores();
        reconhecimento.FiltrarCorrespondencias();

        resultado.CorrespondenciasORB = reconhecimento.QuantidadeCorrespondenciasValidas;
        resultado.PontosReferencia = reconhecimento.QuantidadePontosReferencia;
        resultado.PontosDocumento = reconhecimento.QuantidadePontosDocumento;

        if (resultado.CorrespondenciasORB < 4)
        {
            // DOC-3: sem correspondências suficientes, não reconhecer como CNH.
            resultado.MotivoRejeicao = "Menos de quatro correspondências ORB aprovadas pelo teste de Lowe.";
            resultado.Status = "invalido";
            resultado.Motivos.Add("Documento não reconhecido como CNH.");
            resultado.Mensagem = "Não foi possível identificar uma CNH. " +
                "Verifique o tipo do documento enviado.";
            return resultado;
        }

        // Calcula a homografia utilizando RANSAC
        reconhecimento.CalcularHomografia();
        resultado.Inliers = reconhecimento.QuantidadeInliers;
        resultado.PontuacaoORB = reconhecimento.PontuacaoSimilaridade;

        if (!reconhecimento.HomografiaEncontrada || resultado.Inliers < 4)
        {
            // DOC-3 / DOC-7: uma homografia rejeitada não prova que o documento
            // seja de outro tipo. Quando houve recorte por perspectiva e há
            // correspondências geométricas, a captura pode estar inconclusiva.
            resultado.MotivoRejeicao = reconhecimento.MotivoRejeicaoHomografia;

            if (processamento.perspectivaCorrigida && resultado.Inliers >= 4)
            {
                resultado.Status = "revisao_manual";
                resultado.Motivos.Add(
                    "Não foi possível confirmar o documento com segurança. Envie outra foto, " +
                    "com o documento inteiro visível, bem iluminado e sem inclinação excessiva.");
                resultado.Mensagem = resultado.Motivos[0];
            }
            else
            {
                // Sem evidência geométrica suficiente, não classificar como CNH.
                resultado.Status = "invalido";
                resultado.Motivos.Add("Documento não reconhecido como CNH.");
                resultado.Mensagem = "Não foi possível identificar uma CNH. " +
                    "Verifique o tipo do documento enviado.";
            }

            return resultado;
        }

        // Salva os diagnósticos do ORB, sem repetir o reconhecimento
        using (Mat referenciaORB = reconhecimento.ObterImagemReferenciaParaORB())
            depurador.SalvarImagemDiagnostico(referenciaORB, "13_referencia_utilizada_orb.png");

        using (Mat documentoORB = reconhecimento.ObterImagemDocumentoParaORB())
            depurador.SalvarImagemDiagnostico(documentoORB, "14_documento_utilizado_orb.png");

        using (Mat correspondencias = reconhecimento.GerarImagemCorrespondencias())
            depurador.SalvarImagemDiagnostico(correspondencias, "10_correspondencias_orb.png");

        using (Mat pontosORB = reconhecimento.GerarImagemPontosORB())
            depurador.SalvarImagemDiagnostico(pontosORB, "12_pontos_orb.png");

        // Alinha a CNH com a geometria calculada pelo ORB.
        // Para OCR, preferimos os pixels da imagem original (sem CLAHE),
        // desde que o pré-processador não tenha mudado a geometria.
        // Para fotos rotacionadas ou recortadas, mantém a imagem processada.
        using Mat imagemOriginal = Cv2.ImDecode(dadosImagem, ImreadModes.Color);
        using Mat imagemOriginalRedimensionada = new Mat();
        bool podeUsarOriginal = !processamento.perspectivaCorrigida &&
            !imagemOriginal.Empty() &&
            imagemOriginal.Width * imagemProcessada.Height ==
                imagemOriginal.Height * imagemProcessada.Width;

        if (podeUsarOriginal)
            Cv2.Resize(imagemOriginal, imagemOriginalRedimensionada,
                imagemProcessada.Size(), interpolation: InterpolationFlags.Area);

        using Mat imagemAlinhadaORB = reconhecimento.AlinharDocumento(
            podeUsarOriginal ? imagemOriginalRedimensionada : imagemProcessada);
        using Mat imagemAlinhada = new Mat();
        Cv2.Resize(
            imagemAlinhadaORB,
            imagemAlinhada,
            new OpenCvSharp.Size(imagemReferencia.Width, imagemReferencia.Height),
            interpolation: InterpolationFlags.Linear);

        layoutCNH.ValidarDimensoes(imagemAlinhada);
        depurador.SalvarImagemDiagnostico(imagemAlinhada, "17_cnh_alinhada_orb.png");

        // Mantém o nome antigo do arquivo de diagnóstico, mas agora a
        // imagem salva é realmente a imagem alinhada pela homografia
        depurador.SalvarImagemDiagnostico(imagemAlinhada, "11_cnh_corrigida_homografia.png");

        // Comparação estrutural experimental: usa a imagem ALINHADA,
        // não a foto meramente redimensionada do código anterior
        var comparacaoEstrutural = new ComparacaoEstrutural();
        using Mat mascara = comparacaoEstrutural.CriarMascaraRegioesVariaveis(
            imagemReferencia.Width,
            imagemReferencia.Height);
        depurador.SalvarImagemDiagnostico(mascara, "08_mascara_regioes_variaveis.png");

        using Mat imagemAlinhadaCinza = new Mat();
        if (imagemAlinhada.Channels() == 1)
            imagemAlinhada.CopyTo(imagemAlinhadaCinza);
        else
            Cv2.CvtColor(imagemAlinhada, imagemAlinhadaCinza, ColorConversionCodes.BGR2GRAY);

        // Aviso: a máscara foi desenhada para outra referência e continua
        // provisória. Não usar esta pontuação para aprovação automática.
        resultado.SimilaridadeEstrutural = comparacaoEstrutural.CalcularSimilaridade(
            referenciaCLAHE,
            imagemAlinhadaCinza,
            mascara);

        using (Mat diferenca = comparacaoEstrutural.CriarImagemDiferencasNormalizada(
            referenciaCLAHE,
            imagemAlinhadaCinza,
            mascara))
        {
            depurador.SalvarImagemDiagnostico(
                diferenca,
                "09_diferenca_estrutural_normalizada.png");
        }

        // Recorta os seis campos usando somente o LayoutCNH
        using Mat caixaNome = layoutCNH.RecortarCampo(imagemAlinhada, layoutCNH.Nome);
        using Mat caixaCPF = layoutCNH.RecortarCampo(imagemAlinhada, layoutCNH.CPF);
        using Mat caixaNascimento = layoutCNH.RecortarCampo(imagemAlinhada, layoutCNH.Nascimento);
        using Mat caixaRegistro = layoutCNH.RecortarCampo(imagemAlinhada, layoutCNH.Registro);
        using Mat caixaValidade = layoutCNH.RecortarCampo(imagemAlinhada, layoutCNH.Validade);
        using Mat caixaCategoria = layoutCNH.RecortarCampo(imagemAlinhada, layoutCNH.Categoria);

        depurador.SalvarImagemDiagnostico(caixaNome, "20_caixa_nome.png");
        depurador.SalvarImagemDiagnostico(caixaCPF, "21_caixa_cpf.png");
        depurador.SalvarImagemDiagnostico(caixaNascimento, "22_caixa_nascimento.png");
        depurador.SalvarImagemDiagnostico(caixaRegistro, "23_caixa_registro.png");
        depurador.SalvarImagemDiagnostico(caixaValidade, "24_caixa_validade.png");
        depurador.SalvarImagemDiagnostico(caixaCategoria, "25_caixa_categoria.png");


        // DOC-4: isola a linha do nome sem o rótulo superior.
        // Mantém os caracteres completos e preserva a imagem colorida.
        int inicioNome = (int)(caixaNome.Height * 0.35);
        int alturaNome = caixaNome.Height - inicioNome;

        using Mat nomeSomenteTexto = caixaNome.SubMat(
            new OpenCvSharp.Rect(
                0,
                inicioNome,
                caixaNome.Width,
                alturaNome
            )
        );

        // Salva o recorte para conferir se nenhuma letra foi cortada.
        depurador.SalvarImagemDiagnostico(
            nomeSomenteTexto,
            "28_nome_somente_texto.png"
        );


        // DOC-4: amplia a região da validade para verificar
        // se a ROI original está cortando os caracteres.
        var roiValidade = layoutCNH.Validade;

        int margemHorizontal = 15;
        int margemVertical = 25;

        int xInicial = Math.Max(0, roiValidade.X - margemHorizontal);
        int yInicial = Math.Max(0, roiValidade.Y - margemVertical);

        int xFinal = Math.Min(
            imagemAlinhada.Width,
            roiValidade.Right + margemHorizontal
        );

        int yFinal = Math.Min(
            imagemAlinhada.Height,
            roiValidade.Bottom + margemVertical
        );

        using Mat validadeDiagnostico = imagemAlinhada.SubMat(
            new OpenCvSharp.Rect(
                xInicial,
                yInicial,
                xFinal - xInicial,
                yFinal - yInicial
            )
        );

        // Salva apenas a região ampliada para inspeção visual.
        depurador.SalvarImagemDiagnostico(
            validadeDiagnostico,
            "26_validade_roi_ampliada.png"
        );

        // DOC-4: isola a linha numérica da validade
        // para evitar que o rótulo interfira no OCR.
        int inicioLinha = (int)(validadeDiagnostico.Height * 0.40);
        int fimLinha = (int)(validadeDiagnostico.Height * 0.90);

        using Mat validadeSomenteNumeros = validadeDiagnostico.SubMat(
            new OpenCvSharp.Rect(
                0,
                inicioLinha,
                validadeDiagnostico.Width,
                fimLinha - inicioLinha
            )
        );

        // Salva a região exata enviada ao OCR.
        depurador.SalvarImagemDiagnostico(
            validadeSomenteNumeros,
            "27_validade_somente_numeros.png"
        );


        // DOC-4: lê seis campos e preserva a confiança individual de cada um
        var nome = servicoOCR.LerNomeComConfianca(caixaNome);
        var cpf = servicoOCR.LerCPFComConfianca(caixaCPF);
        var nascimento = servicoOCR.LerDataNascimentoComConfianca(caixaNascimento);
        var registro = servicoOCR.LerNumeroRegistroComConfianca(caixaRegistro);
        var validade = servicoOCR.LerValidadeComConfianca(caixaValidade);
        var categoria = servicoOCR.LerCategoriaComConfianca(caixaCategoria);

        // DOC-4: compara motores nos MESMOS recortes da requisição atual.
        // Em falhas do RapidOCR, mantém os resultados já obtidos com Tesseract.
        try
        {
            // DOC-4: lê somente a linha do nome
            var nomeRapid = rapidOCR.LerTexto(nomeSomenteTexto);
            var cpfRapid = rapidOCR.LerTexto(caixaCPF);
            var nascimentoRapid = rapidOCR.LerTexto(caixaNascimento);
            var validadeRapid = rapidOCR.LerDataComTentativas(validadeSomenteNumeros);
            var categoriaRapid = rapidOCR.LerTexto(caixaCategoria);


            nome = ReconhecimentoRapidOCR.EscolherNome(nome, nomeRapid);
            cpf = ReconhecimentoRapidOCR.EscolherCpf(cpf, cpfRapid);
            nascimento = ReconhecimentoRapidOCR.EscolherData(nascimento, nascimentoRapid, nascimento: true);
            validade = ReconhecimentoRapidOCR.EscolherData(validade, validadeRapid, nascimento: false);
            categoria = ReconhecimentoRapidOCR.EscolherCategoria(categoria, categoriaRapid);

            // O registro permanece com o Tesseract.
        }
        catch (Exception)
        {
            // Mantém os resultados já obtidos com o Tesseract.
        }

        resultado.Nome = nome.Valor;
        resultado.CPF = cpf.Valor;
        resultado.DataNascimento = nascimento.Valor;
        resultado.NumeroRegistro = registro.Valor;
        resultado.Validade = validade.Valor;
        resultado.Categoria = categoria.Valor;
        resultado.ConfiancaNome = nome.Confianca;
        resultado.ConfiancaCPF = cpf.Confianca;
        resultado.ConfiancaDataNascimento = nascimento.Confianca;
        resultado.ConfiancaNumeroRegistro = registro.Confianca;
        resultado.ConfiancaValidade = validade.Confianca;
        resultado.ConfiancaCategoria = categoria.Confianca;

        // DOC-3: reconhecer o tipo não significa validar a autenticidade dos dados.
        resultado.DocumentoReconhecido = true;
        resultado.TipoDocumento = "CNH";
        resultado.MotivoRejeicao = "";

        // DOC-5: executa as validações dos campos extraídos pelo OCR
        validadorCnh.Validar(resultado);

        return resultado;
    }

    private void SalvarCamposDaReferencia(Mat referencia, LayoutCNH layout)
    {
        using Mat nome = layout.RecortarCampo(referencia, layout.Nome);
        using Mat cpf = layout.RecortarCampo(referencia, layout.CPF);
        using Mat nascimento = layout.RecortarCampo(referencia, layout.Nascimento);
        using Mat registro = layout.RecortarCampo(referencia, layout.Registro);
        using Mat validade = layout.RecortarCampo(referencia, layout.Validade);
        using Mat categoria = layout.RecortarCampo(referencia, layout.Categoria);

        depurador.SalvarImagemDiagnostico(nome, "30_referencia_nome.png");
        depurador.SalvarImagemDiagnostico(cpf, "31_referencia_cpf.png");
        depurador.SalvarImagemDiagnostico(nascimento, "32_referencia_nascimento.png");
        depurador.SalvarImagemDiagnostico(registro, "33_referencia_registro.png");
        depurador.SalvarImagemDiagnostico(validade, "34_referencia_validade.png");
        depurador.SalvarImagemDiagnostico(categoria, "35_referencia_categoria.png");
    }

    private static double CalcularNitidez(Mat imagem)
    {
        using Mat laplaciano = new Mat();
        Cv2.Laplacian(imagem, laplaciano, MatType.CV_64F);
        Cv2.MeanStdDev(laplaciano, out _, out var desvio);
        return Math.Pow(desvio.Val0, 2);
    }
}
