
using Microsoft.Extensions.Options;
using OpenCvSharp;
using ValidacaoCNH.Services;

namespace ValidacaoCNH.Tests;

public class DepuradorTests
{
    [Fact]
    public void SalvarImagens_ComDepuracaoDesativada_NaoDeveCriarArquivos()
    {
        // Arrange
        string pastaTemporaria = Path.Combine(
            Path.GetTempPath(),
            Guid.NewGuid().ToString("N")
        );

        var opcoes = Options.Create(new DocCheckOpcoes
        {
            PastaDebug = null
        });

        var depurador = new Depurador(opcoes);

        using var imagem = new Mat(
            new Size(10, 10),
            MatType.CV_8UC1,
            Scalar.White
        );

        // Act
        depurador.SalvarImagens(
            "teste",
            imagem,
            imagem,
            imagem,
            imagem,
            imagem,
            imagem,
            imagem
        );

        // Assert
        Assert.False(Directory.Exists(pastaTemporaria));
    }

    [Fact]
    public void SalvarImagens_ComDepuracaoAtivada_DeveCriarSeteArquivos()
    {
        // Arrange
        string pastaTemporaria = Path.Combine(
            Path.GetTempPath(),
            Guid.NewGuid().ToString("N")
        );

        var opcoes = Options.Create(new DocCheckOpcoes
        {
            PastaDebug = pastaTemporaria
        });

        var depurador = new Depurador(opcoes);

        using var imagem = new Mat(
            new Size(10, 10),
            MatType.CV_8UC1,
            Scalar.White
        );

        string idRequisicao = "teste";

        // Act
        depurador.SalvarImagens(
            idRequisicao,
            imagem,
            imagem,
            imagem,
            imagem,
            imagem,
            imagem,
            imagem
        );

        // Assert
        string pastaRequisicao = Path.Combine(
            pastaTemporaria,
            idRequisicao
        );

        try
        {
            Assert.True(Directory.Exists(pastaRequisicao));

            string[] arquivos = Directory.GetFiles(pastaRequisicao);

            Assert.Equal(7, arquivos.Length);

            Assert.Contains("01_original_redimensionada.png", arquivos.Select(Path.GetFileName));
            Assert.Contains("02_cinza.png", arquivos.Select(Path.GetFileName));
            Assert.Contains("03_sem_ruido.png", arquivos.Select(Path.GetFileName));
            Assert.Contains("04_contraste.png", arquivos.Select(Path.GetFileName));
            Assert.Contains("05_bordas.png", arquivos.Select(Path.GetFileName));
            Assert.Contains("06_contorno_detectado.png", arquivos.Select(Path.GetFileName));
            Assert.Contains("07_recortada_e_corrigida.png", arquivos.Select(Path.GetFileName));
        }
        finally
        {
            if (Directory.Exists(pastaTemporaria))
                Directory.Delete(pastaTemporaria, true);
        }
    }
}
