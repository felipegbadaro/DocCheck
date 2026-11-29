
using OpenCvSharp;

namespace ValidacaoCNH.Services.Reconhecimento;

public class ComparacaoEstrutural
{
    // Dimensões utilizadas para definir as coordenadas da máscara original
    private const int LarguraReferenciaOriginal = 2048;
    private const int AlturaReferenciaOriginal = 1488;

    // Cria uma máscara para ignorar os conteúdos variáveis da CNH
    public Mat CriarMascaraRegioesVariaveis(
        int largura,
        int altura)
    {
        // Verifica se as dimensões são válidas
        if (largura <= 0 || altura <= 0)
        {
            throw new ArgumentException(
                "As dimensões da imagem devem ser maiores que zero."
            );
        }

        // Branco: regiões que serão comparadas
        // Preto: regiões que serão ignoradas
        Mat mascara = new Mat(
            altura,
            largura,
            MatType.CV_8UC1,
            Scalar.White
        );

        // Fotografia do titular
        ExcluirRegiao(mascara, 315, 570, 560, 645);

        // Nome do titular
        ExcluirRegiao(mascara, 380, 455, 1200, 42);

        // Primeira habilitação
        ExcluirRegiao(mascara, 1640, 455, 295, 42);

        // Data, local e UF de nascimento
        ExcluirRegiao(mascara, 935, 560, 995, 48);

        // Data de emissão
        ExcluirRegiao(mascara, 945, 670, 290, 45);

        // Validade
        ExcluirRegiao(mascara, 1280, 670, 300, 45);

        // ACC
        ExcluirRegiao(mascara, 1645, 670, 145, 45);

        // Categoria
        ExcluirRegiao(mascara, 1850, 660, 90, 75);

        // Documento de identidade
        ExcluirRegiao(mascara, 935, 780, 995, 50);

        // CPF
        ExcluirRegiao(mascara, 940, 890, 330, 50);

        // Número de registro
        ExcluirRegiao(mascara, 1325, 890, 280, 50);

        // Categoria de habilitação
        ExcluirRegiao(mascara, 1645, 890, 285, 50);

        // Nacionalidade
        ExcluirRegiao(mascara, 940, 1005, 990, 50);

        // Filiação
        ExcluirRegiao(mascara, 940, 1110, 990, 275);

        // Número vertical lateral
        ExcluirRegiao(mascara, 185, 850, 80, 570);

        // Assinatura do titular
        ExcluirRegiao(mascara, 500, 1260, 260, 95);

        // Registra a quantidade de pixels considerados e ignorados
        int pixelsBrancos = Cv2.CountNonZero(mascara);
        int totalPixels = mascara.Rows * mascara.Cols;
        int pixelsPretos = totalPixels - pixelsBrancos;

        Console.WriteLine(
            $"Pixels brancos (comparados): {pixelsBrancos}"
        );

        Console.WriteLine(
            $"Pixels pretos (ignorados): {pixelsPretos}"
        );

        return mascara;
    }

    // Pinta de preto uma região que não deverá ser comparada
    private void ExcluirRegiao(
        Mat mascara,
        int x,
        int y,
        int largura,
        int altura)
    {
        // Calcula a escala da nova referência
        double escalaX =
            (double)mascara.Width / LarguraReferenciaOriginal;

        double escalaY =
            (double)mascara.Height / AlturaReferenciaOriginal;

        // Ajusta as coordenadas para as novas dimensões
        int novoX = (int)Math.Round(x * escalaX);
        int novoY = (int)Math.Round(y * escalaY);

        int fimX = (int)Math.Round((x + largura) * escalaX);
        int fimY = (int)Math.Round((y + altura) * escalaY);

        // Mantém as coordenadas dentro dos limites da imagem
        novoX = Math.Clamp(novoX, 0, mascara.Width);
        novoY = Math.Clamp(novoY, 0, mascara.Height);

        fimX = Math.Clamp(fimX, 0, mascara.Width);
        fimY = Math.Clamp(fimY, 0, mascara.Height);

        // Calcula as dimensões da região ajustada
        int novaLargura = fimX - novoX;
        int novaAltura = fimY - novoY;

        // Ignora regiões sem área válida
        if (novaLargura <= 0 || novaAltura <= 0)
        {
            return;
        }

        Rect regiao = new Rect(
            novoX,
            novoY,
            novaLargura,
            novaAltura
        );

        Cv2.Rectangle(
            mascara,
            regiao,
            Scalar.Black,
            -1
        );
    }

    // Calcula a similaridade estrutural entre duas imagens
    public double CalcularSimilaridade(
        Mat imagemReferencia,
        Mat imagemCorrigida,
        Mat mascara,
        int toleranciaPixels = 30)
    {
        // Verifica se as imagens estão preenchidas
        if (imagemReferencia.Empty() ||
            imagemCorrigida.Empty() ||
            mascara.Empty())
        {
            throw new ArgumentException(
                "Uma das imagens está vazia."
            );
        }

        // Todas as imagens precisam ter as mesmas dimensões
        if (imagemReferencia.Size() != imagemCorrigida.Size() ||
            imagemReferencia.Size() != mascara.Size())
        {
            throw new ArgumentException(
                "As imagens precisam ter as mesmas dimensões."
            );
        }

        // A comparação exige imagens em escala de cinza
        if (imagemReferencia.Type() != MatType.CV_8UC1 ||
            imagemCorrigida.Type() != MatType.CV_8UC1 ||
            mascara.Type() != MatType.CV_8UC1)
        {
            throw new ArgumentException(
                "As imagens precisam estar em escala de cinza (CV_8UC1)."
            );
        }

        if (toleranciaPixels < 0 || toleranciaPixels > 255)
        {
            throw new ArgumentOutOfRangeException(
                nameof(toleranciaPixels)
            );
        }

        // Calcula a diferença entre os pixels das imagens
        using Mat diferenca = new Mat();

        Cv2.Absdiff(
            imagemReferencia,
            imagemCorrigida,
            diferenca
        );

        // Considera semelhantes os pixels com diferença
        // menor ou igual à tolerância definida
        using Mat pixelsSemelhantes = new Mat();

        Cv2.Threshold(
            diferenca,
            pixelsSemelhantes,
            toleranciaPixels,
            255,
            ThresholdTypes.BinaryInv
        );

        // Aplica a máscara: somente as regiões brancas
        // serão consideradas na comparação
        using Mat pixelsValidos = new Mat();

        Cv2.BitwiseAnd(
            pixelsSemelhantes,
            mascara,
            pixelsValidos
        );

        // Conta os pixels considerados na comparação
        int totalPixelsValidos = Cv2.CountNonZero(mascara);

        int totalPixelsSemelhantes =
            Cv2.CountNonZero(pixelsValidos);

        if (totalPixelsValidos == 0)
        {
            throw new InvalidOperationException(
                "A máscara não possui regiões válidas para comparação."
            );
        }

        // Calcula a porcentagem de similaridade
        return (double)totalPixelsSemelhantes /
               totalPixelsValidos * 100.0;
    }

    // Cria uma imagem de diagnóstico com as diferenças mais visíveis
    public Mat CriarImagemDiferencasNormalizada(
        Mat imagemReferencia,
        Mat imagemCorrigida,
        Mat mascara)
    {
        // Verifica se as imagens estão preenchidas
        if (imagemReferencia.Empty() ||
            imagemCorrigida.Empty() ||
            mascara.Empty())
        {
            throw new ArgumentException(
                "Uma das imagens está vazia."
            );
        }

        // Verifica se todas possuem as mesmas dimensões
        if (imagemReferencia.Size() != imagemCorrigida.Size() ||
            imagemReferencia.Size() != mascara.Size())
        {
            throw new ArgumentException(
                "As imagens precisam ter as mesmas dimensões."
            );
        }

        // Verifica se todas estão em escala de cinza
        if (imagemReferencia.Type() != MatType.CV_8UC1 ||
            imagemCorrigida.Type() != MatType.CV_8UC1 ||
            mascara.Type() != MatType.CV_8UC1)
        {
            throw new ArgumentException(
                "As imagens precisam estar em escala de cinza (CV_8UC1)."
            );
        }

        // Calcula a diferença entre as imagens
        using Mat diferenca = new Mat();

        Cv2.Absdiff(
            imagemReferencia,
            imagemCorrigida,
            diferenca
        );

        // Ignora as regiões pretas da máscara
        using Mat diferencaMascarada = new Mat();

        Cv2.BitwiseAnd(
            diferenca,
            mascara,
            diferencaMascarada
        );

        // Aumenta o contraste das diferenças
        Mat diferencaNormalizada = new Mat();

        Cv2.Normalize(
            diferencaMascarada,
            diferencaNormalizada,
            0,
            255,
            NormTypes.MinMax
        );

        return diferencaNormalizada;
    }
}
