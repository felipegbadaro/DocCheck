using OpenCvSharp;
using System;
using System.Collections.Generic;
using System.Linq;
using ValidacaoCNH.Services.Reconhecimento;

namespace ValidacaoCNH.Services;

public class ReconhecimentoCNH : IDisposable
{
    private Mat imagemReferencia = new Mat();
    private Mat imagemDocumento = new Mat();

    private Mat imagemReferenciaRedimensionada = new Mat();

    private Mat descritoresReferencia = new Mat();
    private Mat descritoresDocumento = new Mat();

    private BFMatcher comparador = new BFMatcher(NormTypes.Hamming,false);

    private DMatch[][] correspondencias = Array.Empty<DMatch[]>();

    private KeyPoint[] pontosReferencia = Array.Empty<KeyPoint>();
    private KeyPoint[] pontosDocumento = Array.Empty<KeyPoint>();

    private DMatch[] correspondenciasFiltradas = Array.Empty<DMatch>();

    private Mat homografia = new Mat();
    private Mat mascaraInliers = new Mat();
    private bool descartado = false;
    private bool homografiaConfiavel = false;
    public string MotivoRejeicaoHomografia { get; private set; } = "Homografia não calculada.";
    public int[] DistribuicaoPontosReferencia { get; private set; } = new int[9];
    public int[] DistribuicaoPontosDocumento { get; private set; } = new int[9];
    public int[] DistribuicaoCorrespondenciasReferencia { get; private set; }= new int[9];
    public int[] DistribuicaoCorrespondenciasDocumento { get; private set; } = new int[9];
    public int QuantidadePontosReferencia => pontosReferencia.Length;
    public int QuantidadePontosDocumento => pontosDocumento.Length;
    public int QuantidadeCorrespondenciasValidas => correspondenciasFiltradas.Length;
    private readonly AnaliseGeometrica analiseGeometrica = new();
    private int[] distribuicaoInliersReferencia = new int[9];
    private int[] distribuicaoInliersDocumento = new int[9];
    public int RegioesComInliersReferencia => distribuicaoInliersReferencia.Count(quantidade => quantidade > 0);
    public int RegioesComInliersDocumento => distribuicaoInliersDocumento.Count(quantidade => quantidade > 0);

    // Compatibilidade entre as distribuições espaciais dos inliers
    public double CompatibilidadeDistribuicao { get; private set; }

    // Taxa de correspondência dos pontos em cada região da referência
    public double[] TaxasCorrespondenciaPorRegiao { get; private set; }
        = new double[9];

    // Cobertura espacial dos inliers na referência
    public double CoberturaRegionalReferencia { get; private set; }

    // Maior quantidade de inliers concentrada em uma região
    public int MaiorConcentracaoInliersReferencia { get; private set; }

    // Porcentagem de inliers concentrada na região com maior ocorrência
    public double ConcentracaoPercentualInliersReferencia { get; private set; }

    public int QuantidadeInliers
    {
        get
        {
            VerificarDescarte();

            return mascaraInliers.Empty()
                ? 0
                : Cv2.CountNonZero(mascaraInliers);
        }
    }

    // Calcula a porcentagem de correspondências aprovadas pelo RANSAC
    public double PontuacaoSimilaridade
    {
        get
        {
            VerificarDescarte();

            if (QuantidadeCorrespondenciasValidas == 0)
                return 0;

            return (double)QuantidadeInliers /
                QuantidadeCorrespondenciasValidas * 100;
        }
    }

    // Informa se a homografia foi calculada
    public bool HomografiaEncontrada
    {
        get
        {
            VerificarDescarte();
            return !homografia.Empty() && homografiaConfiavel;
        }
    }

    public void DefinirImagemReferencia(Mat imagem)
    {
        VerificarDescarte();
        ArgumentNullException.ThrowIfNull(imagem);

        if (imagem.Empty())
        {
            throw new ArgumentException(
                "A imagem de referência não pode estar vazia."
            );
        }

        imagemReferencia.Dispose();
        imagemReferencia = imagem.Clone();
    }

    public void DefinirImagemDocumento(Mat imagem)
    {
        VerificarDescarte();
        ArgumentNullException.ThrowIfNull(imagem);

        if (imagem.Empty())
        {
            throw new ArgumentException(
                "A imagem do documento está vazia."
            );
        }

        imagemDocumento.Dispose();
        imagemDocumento = imagem.Clone();
    }

    public void DetectarPontosEDescritores()
    {
        VerificarDescarte();

        if (imagemReferencia.Empty() || imagemDocumento.Empty())
        {
            throw new InvalidOperationException(
                "As imagens de referência e documento precisam ser definidas."
            );
        }

        // Cria cópias locais das imagens
        using var referenciaLocal = imagemReferencia.Clone();
        using var documentoLocal = imagemDocumento.Clone();

        // Redimensiona a referência para as dimensões do documento
        imagemReferenciaRedimensionada.Dispose();
        imagemReferenciaRedimensionada = new Mat();

        // Redimensiona a referência preservando sua proporção original
double escala = Math.Min(
    (double)documentoLocal.Cols / referenciaLocal.Cols,
    (double)documentoLocal.Rows / referenciaLocal.Rows
);

int novaLargura = (int)Math.Round(
    referenciaLocal.Cols * escala
);

int novaAltura = (int)Math.Round(
    referenciaLocal.Rows * escala
);

// Redimensiona a referência sem deformar a CNH
Cv2.Resize(
    referenciaLocal,
    imagemReferenciaRedimensionada,
    new Size(novaLargura, novaAltura),
    interpolation: InterpolationFlags.Area
);

        // Cria o detector ORB
        using var orb = ORB.Create(
            nFeatures: 3000,
            scaleFactor: 1.2f,
            nLevels: 12,
            fastThreshold: 10
        );

        // Detecta pontos e descritores da referência redimensionada
        descritoresReferencia.Dispose();
        descritoresReferencia = new Mat();

        orb.DetectAndCompute(
            imagemReferenciaRedimensionada,
            null,
            out pontosReferencia,
            descritoresReferencia
        );

        // Detecta pontos e descritores do documento
        descritoresDocumento.Dispose();
        descritoresDocumento = new Mat();

        orb.DetectAndCompute(
            documentoLocal,
            null,
            out pontosDocumento,
            descritoresDocumento
        );

        // Calcula a distribuição dos pontos-chave nas nove regiões
        DistribuicaoPontosReferencia =
            CalcularDistribuicaoPontos(
                pontosReferencia,
                imagemReferenciaRedimensionada.Cols,
                imagemReferenciaRedimensionada.Rows
            );

        DistribuicaoPontosDocumento =
            CalcularDistribuicaoPontos(
                pontosDocumento,
                documentoLocal.Cols,
                documentoLocal.Rows
            );

        // Limpa resultados de execuções anteriores
        correspondencias = Array.Empty<DMatch[]>();
        correspondenciasFiltradas = Array.Empty<DMatch>();

    }

    public void CompararDescritores()
    {
        VerificarDescarte();

        if (descritoresReferencia.Empty() ||
            descritoresDocumento.Empty())
        {
            throw new InvalidOperationException(
                "Não existem descritores suficientes para comparação."
            );
        }

        correspondencias = comparador.KnnMatch(
            descritoresReferencia,
            descritoresDocumento,
            2
        );
    }

    public void FiltrarCorrespondencias()
    {
        VerificarDescarte();

        List<DMatch> correspondenciasBoas = new();

        // Limite experimental do teste de Lowe
        const double razaoLowe = 0.75;

        foreach (var grupo in correspondencias)
        {
            if (grupo.Length < 2)
                continue;

            // Compara a melhor correspondência com a segunda melhor
            if (grupo[0].Distance < razaoLowe * grupo[1].Distance)
            {
                correspondenciasBoas.Add(grupo[0]);
            }
        }

        correspondenciasFiltradas = correspondenciasBoas.ToArray();

        // Calcula a distribuição das correspondências aprovadas pelo Lowe
        DistribuicaoCorrespondenciasReferencia =
            CalcularDistribuicaoCorrespondencias(
                correspondenciasFiltradas,
                pontosReferencia,
                imagemReferenciaRedimensionada.Cols,
                imagemReferenciaRedimensionada.Rows
            );

        DistribuicaoCorrespondenciasDocumento =
            CalcularDistribuicaoCorrespondencias(
                correspondenciasFiltradas,
                pontosDocumento,
                imagemDocumento.Cols,
                imagemDocumento.Rows,
                usarDocumento: true
            );

    }

    // Divide a imagem em nove regiões e conta os pontos-chave encontrados
    private int[] CalcularDistribuicaoPontos(
        KeyPoint[] pontos,
        int largura,
        int altura)
    {
        int[] distribuicao = new int[9];

        if (largura <= 0 || altura <= 0)
            return distribuicao;

        foreach (var ponto in pontos)
        {
            int regiao = ObterIndiceRegiao(
                ponto.Pt,
                largura,
                altura
            );

            if (regiao >= 0)
                distribuicao[regiao]++;
        }

        return distribuicao;
    }

    // Conta as correspondências aprovadas pelo Lowe em cada região
    private int[] CalcularDistribuicaoCorrespondencias(
        DMatch[] correspondencias,
        KeyPoint[] pontos,
        int largura,
        int altura,
        bool usarDocumento = false)
    {
        int[] distribuicao = new int[9];

        if (largura <= 0 || altura <= 0)
            return distribuicao;

        foreach (var correspondencia in correspondencias)
        {
            int indicePonto = usarDocumento
                ? correspondencia.TrainIdx
                : correspondencia.QueryIdx;

            if (indicePonto < 0 || indicePonto >= pontos.Length)
                continue;

            int regiao = ObterIndiceRegiao(
                pontos[indicePonto].Pt,
                largura,
                altura
            );

            if (regiao >= 0)
                distribuicao[regiao]++;
        }

        return distribuicao;
    }

    // Identifica a região correspondente à posição de um ponto
    private int ObterIndiceRegiao(
        Point2f ponto,
        int largura,
        int altura)
    {
        if (ponto.X < 0 || ponto.X >= largura ||
            ponto.Y < 0 || ponto.Y >= altura)
        {
            return -1;
        }

        int coluna = Math.Min(
            (int)(ponto.X / largura * 3),
            2
        );

        int linha = Math.Min(
            (int)(ponto.Y / altura * 3),
            2
        );

        return linha * 3 + coluna;
    }

    public void CalcularHomografia()
    {
        VerificarDescarte();

        if (correspondenciasFiltradas.Length < 4)
        {
            throw new InvalidOperationException(
                "Não há correspondências suficientes para calcular a homografia."
            );
        }

        Point2f[] pontosReferenciaFiltrados =
            new Point2f[correspondenciasFiltradas.Length];

        Point2f[] pontosDocumentoFiltrados =
            new Point2f[correspondenciasFiltradas.Length];

        for (int i = 0; i < correspondenciasFiltradas.Length; i++)
        {
            pontosReferenciaFiltrados[i] =
                pontosReferencia[correspondenciasFiltradas[i].QueryIdx].Pt;

            pontosDocumentoFiltrados[i] =
                pontosDocumento[correspondenciasFiltradas[i].TrainIdx].Pt;
        }

        using var pontosReferenciaMat =
            Mat.FromArray(pontosReferenciaFiltrados);

        using var pontosDocumentoMat =
            Mat.FromArray(pontosDocumentoFiltrados);

        // Libera os resultados de uma execução anterior
        homografiaConfiavel = false;
        MotivoRejeicaoHomografia = "Homografia não calculada.";
        homografia.Dispose();
        mascaraInliers.Dispose();

        homografia = new Mat();
        mascaraInliers = new Mat();

        distribuicaoInliersReferencia = new int[9];
        distribuicaoInliersDocumento = new int[9];
        TaxasCorrespondenciaPorRegiao = new double[9];
        CompatibilidadeDistribuicao = 0;

        CoberturaRegionalReferencia = 0;
        MaiorConcentracaoInliersReferencia = 0;
        ConcentracaoPercentualInliersReferencia = 0;

        // Calcula a homografia utilizando RANSAC
        using var mascaraLocal = new Mat();

        using var homografiaLocal = Cv2.FindHomography(
            pontosReferenciaMat,
            pontosDocumentoMat,
            HomographyMethods.Ransac,
            5,
            mask: mascaraLocal
        );

        // Armazena a homografia calculada
        if (!homografiaLocal.Empty())
        {
            homografia = homografiaLocal.Clone();


        }

        // Armazena a máscara de inliers gerada pelo RANSAC
        if (!mascaraLocal.Empty())
        {
            mascaraInliers = mascaraLocal.Clone();

            // Analisa a distribuição espacial dos inliers na referência e no documento
            (distribuicaoInliersReferencia, distribuicaoInliersDocumento) =
                analiseGeometrica.CalcularDistribuicaoInliers(
                    pontosReferenciaFiltrados,
                    pontosDocumentoFiltrados,
                    mascaraInliers,
                    imagemReferenciaRedimensionada.Cols,
                    imagemReferenciaRedimensionada.Rows,
                    imagemDocumento.Cols,
                    imagemDocumento.Rows
                );

            // Calcula a compatibilidade entre as distribuições espaciais
            CompatibilidadeDistribuicao =
                analiseGeometrica.CalcularCompatibilidadeDistribuicao(
                    distribuicaoInliersReferencia,
                    distribuicaoInliersDocumento
                );

            // Calcula a taxa de correspondência dos pontos por região
            TaxasCorrespondenciaPorRegiao =
                analiseGeometrica.CalcularTaxaCorrespondenciaPorRegiao(
                    pontosReferencia,
                    pontosReferenciaFiltrados,
                    mascaraInliers,
                    imagemReferenciaRedimensionada.Cols,
                    imagemReferenciaRedimensionada.Rows
                );

            // Analisa a cobertura regional dos inliers na referência
            var coberturaRegional =
                analiseGeometrica.CalcularCoberturaRegional(
                    distribuicaoInliersReferencia
                );

            CoberturaRegionalReferencia =
                coberturaRegional.coberturaPercentual;

            MaiorConcentracaoInliersReferencia =
                coberturaRegional.maiorConcentracao;

            ConcentracaoPercentualInliersReferencia =
                coberturaRegional.concentracaoPercentual;
        }

        // Rejeita transformações incompatíveis com a geometria do documento
        homografiaConfiavel = ValidarHomografia(out string motivo);
        MotivoRejeicaoHomografia = motivo;

    }

    // Verifica se os pontos RANSAC e os cantos projetados formam uma CNH plausível
    private bool ValidarHomografia(out string motivo)
    {
        motivo = "Homografia inválida ou não calculada.";

        if (homografia.Empty() || mascaraInliers.Empty() ||
            imagemReferenciaRedimensionada.Empty() || imagemDocumento.Empty())
            return false;

        // Evita aceitar uma transformação sustentada por poucos pontos
        if (QuantidadeInliers < 10 || PontuacaoSimilaridade < 25)
        {
            motivo = "Poucos inliers ou proporção insuficiente de correspondências.";
            return false;
        }

        if (RegioesComInliersReferencia < 2 ||
            ConcentracaoPercentualInliersReferencia > 85)
        {
            motivo = "Os inliers estão excessivamente concentrados.";
            return false;
        }

        int largura = imagemReferenciaRedimensionada.Width;
        int altura = imagemReferenciaRedimensionada.Height;

        Point2f[] cantosReferencia =
        {
            new Point2f(0, 0),
            new Point2f(largura - 1, 0),
            new Point2f(largura - 1, altura - 1),
            new Point2f(0, altura - 1)
        };

        Point2f[] cantosProjetados = new Point2f[4];

        for (int i = 0; i < cantosReferencia.Length; i++)
        {
            double x = cantosReferencia[i].X;
            double y = cantosReferencia[i].Y;

            double divisor = homografia.At<double>(2, 0) * x +
                             homografia.At<double>(2, 1) * y +
                             homografia.At<double>(2, 2);

            if (!double.IsFinite(divisor) || Math.Abs(divisor) < 1e-9)
            {
                motivo = "A homografia projeta um canto para o infinito.";
                return false;
            }

            double novoX = (homografia.At<double>(0, 0) * x +
                            homografia.At<double>(0, 1) * y +
                            homografia.At<double>(0, 2)) / divisor;
            double novoY = (homografia.At<double>(1, 0) * x +
                            homografia.At<double>(1, 1) * y +
                            homografia.At<double>(1, 2)) / divisor;

            if (!double.IsFinite(novoX) || !double.IsFinite(novoY))
            {
                motivo = "Coordenadas projetadas inválidas.";
                return false;
            }

            // Admite uma pequena margem fora da fotografia
            double margemX = imagemDocumento.Width * 0.10;
            double margemY = imagemDocumento.Height * 0.10;
            if (novoX < -margemX || novoY < -margemY ||
                novoX > imagemDocumento.Width + margemX ||
                novoY > imagemDocumento.Height + margemY)
            {
                motivo = "A CNH projetada ultrapassa os limites da fotografia.";
                return false;
            }

            cantosProjetados[i] = new Point2f((float)novoX, (float)novoY);
        }

        // Os quatro cantos devem formar um quadrilátero convexo
        Point[] cantosInteiros = cantosProjetados
            .Select(p => new Point((int)Math.Round(p.X), (int)Math.Round(p.Y)))
            .ToArray();

        if (!Cv2.IsContourConvex(cantosInteiros))
        {
            motivo = "Os cantos não formam um quadrilátero convexo.";
            return false;
        }

        double areaProjetada = Cv2.ContourArea(cantosInteiros);
        double areaFotografia = (double)imagemDocumento.Width * imagemDocumento.Height;
        double fracaoArea = areaProjetada / areaFotografia;

        if (fracaoArea < 0.08 || fracaoArea > 1.10)
        {
            motivo = "Área projetada incompatível com a fotografia.";
            return false;
        }

        motivo = "Homografia geometricamente plausível.";
        return true;
    }

    // Gera uma imagem para visualizar as correspondências ORB
    public Mat GerarImagemCorrespondencias()
    {
        VerificarDescarte();

        if (imagemReferenciaRedimensionada.Empty() ||
            imagemDocumento.Empty())
        {
            throw new InvalidOperationException(
                "As imagens precisam estar definidas."
            );
        }

        if (correspondenciasFiltradas.Length == 0)
        {
            throw new InvalidOperationException(
                "Não existem correspondências para visualizar."
            );
        }

        if (mascaraInliers.Empty())
        {
            throw new InvalidOperationException(
                "A homografia precisa ser calculada antes da visualização."
            );
        }

        if (mascaraInliers.Total() != correspondenciasFiltradas.Length)
        {
            throw new InvalidOperationException(
                "A máscara de inliers não corresponde às correspondências."
            );
        }

        // Converte as imagens para BGR, permitindo desenhar em cores
        using var referenciaColorida = ConverterParaColorida(
            imagemReferenciaRedimensionada
        );

        using var documentoColorido = ConverterParaColorida(
            imagemDocumento
        );

        // Cria uma imagem com as duas imagens lado a lado
        int altura = Math.Max(
            referenciaColorida.Rows,
            documentoColorido.Rows
        );

        int largura =
            referenciaColorida.Cols + documentoColorido.Cols;

        Mat imagemCorrespondencias = new(
            altura,
            largura,
            MatType.CV_8UC3,
            Scalar.Black
        );

        // Copia as imagens para a imagem de visualização
        using (var regiaoReferencia = new Mat(
            imagemCorrespondencias,
            new Rect(
                0,
                0,
                referenciaColorida.Cols,
                referenciaColorida.Rows
            )))
        {
            referenciaColorida.CopyTo(regiaoReferencia);
        }

        using (var regiaoDocumento = new Mat(
            imagemCorrespondencias,
            new Rect(
                referenciaColorida.Cols,
                0,
                documentoColorido.Cols,
                documentoColorido.Rows
            )))
        {
            documentoColorido.CopyTo(regiaoDocumento);
        }

        // Desenha as correspondências entre as duas imagens
        for (int i = 0; i < correspondenciasFiltradas.Length; i++)
        {
            DMatch correspondencia = correspondenciasFiltradas[i];

            Point2f pontoReferencia =
                pontosReferencia[correspondencia.QueryIdx].Pt;

            Point2f pontoDocumento =
                pontosDocumento[correspondencia.TrainIdx].Pt;

            // Desloca o ponto do documento para o lado direito
            Point pontoInicial = new(
                (int)Math.Round(pontoReferencia.X),
                (int)Math.Round(pontoReferencia.Y)
            );

            Point pontoFinal = new(
                (int)Math.Round(pontoDocumento.X) +
                    referenciaColorida.Cols,
                (int)Math.Round(pontoDocumento.Y)
            );

            // Verifica se a correspondência foi aprovada pelo RANSAC
            bool inlier = mascaraInliers.At<byte>(i, 0) != 0;

            // Verde: inlier | Vermelho: correspondência rejeitada
            Scalar cor = inlier
                ? new Scalar(0, 255, 0)
                : new Scalar(0, 0, 255);

            Cv2.Line(
                imagemCorrespondencias,
                pontoInicial,
                pontoFinal,
                cor,
                2
            );

            // Marca os pontos correspondentes
            Cv2.Circle(
                imagemCorrespondencias,
                pontoInicial,
                4,
                cor,
                -1
            );

            Cv2.Circle(
                imagemCorrespondencias,
                pontoFinal,
                4,
                cor,
                -1
            );
        }

        return imagemCorrespondencias;
    }
    // Gera uma imagem para visualizar os pontos ORB detectados
public Mat GerarImagemPontosORB()
{
    VerificarDescarte();

    if (imagemReferenciaRedimensionada.Empty() ||
        imagemDocumento.Empty())
    {
        throw new InvalidOperationException(
            "As imagens precisam estar definidas."
        );
    }

    // Converte as imagens para BGR
    using var referenciaColorida = ConverterParaColorida(
        imagemReferenciaRedimensionada
    );

    using var documentoColorido = ConverterParaColorida(
        imagemDocumento
    );

    // Desenha os pontos ORB da referência
    Mat referenciaComPontos = new();

    Cv2.DrawKeypoints(
        referenciaColorida,
        pontosReferencia,
        referenciaComPontos,
        new Scalar(0, 255, 0),
        DrawMatchesFlags.DrawRichKeypoints
    );

    // Desenha os pontos ORB do documento
    Mat documentoComPontos = new();

    Cv2.DrawKeypoints(
        documentoColorido,
        pontosDocumento,
        documentoComPontos,
        new Scalar(0, 255, 0),
        DrawMatchesFlags.DrawRichKeypoints
    );

    // Cria uma imagem com as duas imagens lado a lado
    int altura = Math.Max(
        referenciaComPontos.Rows,
        documentoComPontos.Rows
    );

    int largura =
        referenciaComPontos.Cols +
        documentoComPontos.Cols;

    Mat resultado = new(
        altura,
        largura,
        MatType.CV_8UC3,
        Scalar.Black
    );

    using (var regiaoReferencia = new Mat(
        resultado,
        new Rect(
            0,
            0,
            referenciaComPontos.Cols,
            referenciaComPontos.Rows
        )))
    {
        referenciaComPontos.CopyTo(regiaoReferencia);
    }

    using (var regiaoDocumento = new Mat(
        resultado,
        new Rect(
            referenciaComPontos.Cols,
            0,
            documentoComPontos.Cols,
            documentoComPontos.Rows
        )))
    {
        documentoComPontos.CopyTo(regiaoDocumento);
    }

    referenciaComPontos.Dispose();
    documentoComPontos.Dispose();

    return resultado;
}

    // Converte uma imagem para o formato colorido BGR
    private Mat ConverterParaColorida(Mat imagem)
    {
        Mat resultado = new();

        if (imagem.Channels() == 1)
        {
            Cv2.CvtColor(
                imagem,
                resultado,
                ColorConversionCodes.GRAY2BGR
            );
        }
        else if (imagem.Channels() == 3)
        {
            imagem.CopyTo(resultado);
        }
        else if (imagem.Channels() == 4)
        {
            Cv2.CvtColor(
                imagem,
                resultado,
                ColorConversionCodes.BGRA2BGR
            );
        }
        else
        {
            resultado.Dispose();

            throw new InvalidOperationException(
                "Formato de imagem não suportado."
            );
        }

        return resultado;
    }

    // Retorna uma cópia da imagem de referência utilizada pelo ORB
public Mat ObterImagemReferenciaParaORB()
{
    VerificarDescarte();

    if (imagemReferenciaRedimensionada.Empty())
    {
        throw new InvalidOperationException(
            "A imagem de referência ainda não foi preparada para o ORB."
        );
    }

    return imagemReferenciaRedimensionada.Clone();
}

// Retorna uma cópia da imagem do documento utilizada pelo ORB
public Mat ObterImagemDocumentoParaORB()
{
    VerificarDescarte();

    if (imagemDocumento.Empty())
    {
        throw new InvalidOperationException(
            "A imagem do documento ainda não foi definida."
        );
    }

    return imagemDocumento.Clone();
}

    // Retorna uma cópia da homografia calculada
    public Mat ObterHomografia()
    {
        VerificarDescarte();

        if (homografia.Empty())
        {
            throw new InvalidOperationException(
                "A homografia ainda não foi calculada."
            );
        }

        return homografia.Clone();
    }

    // Alinha o documento utilizando a homografia calculada pelo ORB
    public Mat AlinharDocumento(Mat imagem)
    {
        VerificarDescarte();

        if (!HomografiaEncontrada)
        {
            throw new InvalidOperationException(
                "Não existe uma homografia confiável para alinhar o documento: " + MotivoRejeicaoHomografia
            );
        }

        if (imagem.Empty())
        {
            throw new ArgumentException(
                "A imagem do documento está vazia."
            );
        }

        if (imagemReferenciaRedimensionada.Empty())
        {
            throw new InvalidOperationException(
                "A referência do ORB não está disponível."
            );
        }

        if (imagem.Size() != imagemDocumento.Size())
        {
            throw new ArgumentException(
                "A imagem deve ter as mesmas dimensões da utilizada pelo ORB."
            );
        }

        // Cria a homografia inversa: documento para referência
        using Mat homografiaInversa = new Mat();

        double determinante = Cv2.Invert(
            homografia,
            homografiaInversa
        );

        if (Math.Abs(determinante) < 1e-12)
        {
            throw new InvalidOperationException(
                "A homografia não pôde ser invertida."
            );
        }

        // Alinha a imagem às dimensões da referência usada pelo ORB
        Mat imagemAlinhada = new Mat();

        Cv2.WarpPerspective(
            imagem,
            imagemAlinhada,
            homografiaInversa,
            imagemReferenciaRedimensionada.Size(),
            InterpolationFlags.Linear,
            BorderTypes.Constant,
            Scalar.Black
        );

        return imagemAlinhada;
    }


    // Alinha a foto original diretamente na resolução da referência.
    // A homografia foi calculada entre referência reduzida e documento reduzido.
    // Corrigimos a escala dos dois lados antes de aplicar o warp na foto original.
    public Mat AlinharDocumentoAltaResolucao(Mat imagemOriginal, Size tamanhoSaida)
    {
        VerificarDescarte();

        if (!HomografiaEncontrada)
            throw new InvalidOperationException(
                "Não existe uma homografia confiável: " + MotivoRejeicaoHomografia);

        ArgumentNullException.ThrowIfNull(imagemOriginal);

        if (imagemOriginal.Empty() || tamanhoSaida.Width <= 0 || tamanhoSaida.Height <= 0)
            throw new ArgumentException("Imagem original ou dimensões de saída inválidas.");

        if (imagemDocumento.Empty() || imagemReferenciaRedimensionada.Empty())
            throw new InvalidOperationException("As dimensões utilizadas pelo ORB não estão disponíveis.");

        // A transformação do ORB mapeia referência reduzida -> documento reduzido.
        // Para alinhar a foto original precisamos da transformação inversa.
        using Mat homografiaInversa = new Mat();
        double determinante = Cv2.Invert(homografia, homografiaInversa);

        if (Math.Abs(determinante) < 1e-12)
            throw new InvalidOperationException("A homografia não pôde ser invertida.");

        double fatorDocumentoX = (double)imagemDocumento.Width / imagemOriginal.Width;
        double fatorDocumentoY = (double)imagemDocumento.Height / imagemOriginal.Height;
        double fatorReferenciaX = (double)tamanhoSaida.Width / imagemReferenciaRedimensionada.Width;
        double fatorReferenciaY = (double)tamanhoSaida.Height / imagemReferenciaRedimensionada.Height;

        // H_final = EscalaSaida * H_inversa * EscalaEntrada.
        // Assim cada pixel da foto original é transformado uma única vez.
        using Mat homografiaAjustada = new Mat(3, 3, MatType.CV_64FC1);
        for (int linha = 0; linha < 3; linha++)
        {
            double fatorLinha = linha == 0 ? fatorReferenciaX :
                                linha == 1 ? fatorReferenciaY : 1.0;

            for (int coluna = 0; coluna < 3; coluna++)
            {
                double fatorColuna = coluna == 0 ? fatorDocumentoX :
                                     coluna == 1 ? fatorDocumentoY : 1.0;
                homografiaAjustada.Set(linha, coluna,
                    fatorLinha * homografiaInversa.At<double>(linha, coluna) * fatorColuna);
            }
        }

        Mat imagemAlinhada = new Mat();
        Cv2.WarpPerspective(
            imagemOriginal,
            imagemAlinhada,
            homografiaAjustada,
            tamanhoSaida,
            InterpolationFlags.Linear,
            BorderTypes.Constant,
            Scalar.Black);

        return imagemAlinhada;
    }

    private void VerificarDescarte()
    {
        if (descartado)
        {
            throw new ObjectDisposedException(
                nameof(ReconhecimentoCNH)
            );
        }
    }

    public void Dispose()
    {
        if (descartado)
        {
            return;
        }

        imagemReferencia.Dispose();
        imagemDocumento.Dispose();

        imagemReferenciaRedimensionada.Dispose();

        descritoresReferencia.Dispose();
        descritoresDocumento.Dispose();

        comparador.Dispose();

        homografia.Dispose();
        mascaraInliers.Dispose();

        descartado = true;
    }
}
