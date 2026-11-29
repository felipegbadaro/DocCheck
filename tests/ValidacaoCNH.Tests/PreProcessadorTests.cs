
using Microsoft.Extensions.Options;
using OpenCvSharp;
using ValidacaoCNH.Services;

namespace ValidacaoCNH.Tests;

public class PreProcessadorTests
{
    private PreProcessador CriarPreProcessador()
    {
        // Desativa a depuração durante os testes
        var opcoes = Options.Create(new DocCheckOpcoes
        {
            PastaDebug = null
        });

        var depurador = new Depurador(opcoes);

        return new PreProcessador(depurador);
    }

    private byte[] CriarImagemSintetica(bool comDocumento)
    {
        // Cria uma imagem colorida com fundo escuro
        using var imagem = new Mat(
            new Size(1000, 800),
            MatType.CV_8UC3,
            new Scalar(30, 30, 30)
        );

        if (comDocumento)
        {
            // Desenha um documento branco no centro da imagem
            Cv2.Rectangle(
                imagem,
                new Point(150, 150),
                new Point(850, 650),
                new Scalar(240, 240, 240),
                -1
            );
        }

        // Codifica a imagem em PNG para simular um arquivo recebido
        Cv2.ImEncode(".png", imagem, out byte[] dadosImagem);

        return dadosImagem;
    }

    private static class ImagemParaRotacao
    {
        public const byte CantoSuperiorEsquerdo = 10;
        public const byte CantoSuperiorDireito = 50;
        public const byte CantoInferiorEsquerdo = 100;
        public const byte CantoInferiorDireito = 200;
    }

    private Mat CriarImagemParaRotacao()
    {
        var imagem = new Mat(
            new Size(2, 2),
            MatType.CV_8UC1
        );

        imagem.Set(0, 0, ImagemParaRotacao.CantoSuperiorEsquerdo);
        imagem.Set(0, 1, ImagemParaRotacao.CantoSuperiorDireito);
        imagem.Set(1, 0, ImagemParaRotacao.CantoInferiorEsquerdo);
        imagem.Set(1, 1, ImagemParaRotacao.CantoInferiorDireito);

        return imagem;
    }

    [Fact]
    public void Rotacionar_0Graus_DeveManterImagemOriginal()
    {
        var preProcessador = CriarPreProcessador();

        using var imagem = CriarImagemParaRotacao();

        using var resultado = preProcessador.Rotacionar(imagem, 0);

        Assert.Equal(ImagemParaRotacao.CantoSuperiorEsquerdo, resultado.At<byte>(0, 0));
        Assert.Equal(ImagemParaRotacao.CantoSuperiorDireito, resultado.At<byte>(0, 1));
        Assert.Equal(ImagemParaRotacao.CantoInferiorEsquerdo, resultado.At<byte>(1, 0));
        Assert.Equal(ImagemParaRotacao.CantoInferiorDireito, resultado.At<byte>(1, 1));
    }

    [Fact]
    public void Rotacionar_90Graus_DeveRotacionarNoSentidoHorario()
    {
        var preProcessador = CriarPreProcessador();

        using var imagem = CriarImagemParaRotacao();

        using var resultado = preProcessador.Rotacionar(imagem, 90);

        Assert.Equal(ImagemParaRotacao.CantoInferiorEsquerdo, resultado.At<byte>(0, 0));
        Assert.Equal(ImagemParaRotacao.CantoSuperiorEsquerdo, resultado.At<byte>(0, 1));
        Assert.Equal(ImagemParaRotacao.CantoInferiorDireito, resultado.At<byte>(1, 0));
        Assert.Equal(ImagemParaRotacao.CantoSuperiorDireito, resultado.At<byte>(1, 1));
    }

    [Fact]
    public void Rotacionar_180Graus_DeveInverterImagem()
    {
        var preProcessador = CriarPreProcessador();

        using var imagem = CriarImagemParaRotacao();

        using var resultado = preProcessador.Rotacionar(imagem, 180);

        Assert.Equal(ImagemParaRotacao.CantoInferiorDireito, resultado.At<byte>(0, 0));
        Assert.Equal(ImagemParaRotacao.CantoInferiorEsquerdo, resultado.At<byte>(0, 1));
        Assert.Equal(ImagemParaRotacao.CantoSuperiorDireito, resultado.At<byte>(1, 0));
        Assert.Equal(ImagemParaRotacao.CantoSuperiorEsquerdo, resultado.At<byte>(1, 1));
    }

    [Fact]
    public void Rotacionar_270Graus_DeveRotacionarNoSentidoAntiHorario()
    {
        var preProcessador = CriarPreProcessador();

        using var imagem = CriarImagemParaRotacao();

        using var resultado = preProcessador.Rotacionar(imagem, 270);

        Assert.Equal(ImagemParaRotacao.CantoSuperiorDireito, resultado.At<byte>(0, 0));
        Assert.Equal(ImagemParaRotacao.CantoInferiorDireito, resultado.At<byte>(0, 1));
        Assert.Equal(ImagemParaRotacao.CantoSuperiorEsquerdo, resultado.At<byte>(1, 0));
        Assert.Equal(ImagemParaRotacao.CantoInferiorEsquerdo, resultado.At<byte>(1, 1));
    }

    [Fact]
    public void Processar_ComDocumento_DeveRetornarImagemNoTamanhoDoModelo()
    {
        // Arrange
        var preProcessador = CriarPreProcessador();
        byte[] dadosImagem = CriarImagemSintetica(true);

        // Act
       var (imagemProcessada, imagemCinza, perspectivaCorrigida) =
    preProcessador.Processar(dadosImagem);

        using (imagemProcessada)
        using (imagemCinza)
        {
            // Assert
            Assert.Equal(869, imagemProcessada.Width);
            Assert.Equal(630, imagemProcessada.Height);

            Assert.Equal(869, imagemCinza.Width);
            Assert.Equal(630, imagemCinza.Height);
        }
    }

    [Fact]
    public void Processar_SemDocumento_DeveManterImagemInteira()
    {
        // Arrange
        var preProcessador = CriarPreProcessador();
        byte[] dadosImagem = CriarImagemSintetica(false);

        // Act
        var (imagemProcessada, imagemCinza, _) = preProcessador.Processar(dadosImagem);;

        using (imagemProcessada)
        using (imagemCinza)
        {
            // Assert
            Assert.Equal(1000, imagemProcessada.Width);
            Assert.Equal(800, imagemProcessada.Height);

            Assert.Equal(1000, imagemCinza.Width);
            Assert.Equal(800, imagemCinza.Height);
        }
    }
}
