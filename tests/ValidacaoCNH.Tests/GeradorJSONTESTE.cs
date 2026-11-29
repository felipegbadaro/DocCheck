using ValidacaoCNH.Models;
using ValidacaoCNH.Services.Gerador;

namespace ValidacaoCNH.Tests;

public class GeradorJSONTests
{
    [Fact]
    public void Gerar_DeveRetornarJSONValido()
    {
        // Arrange
        var gerador = new GeradorJSON();

        var resposta = new RespostaCNH
        {
            DocumentoReconhecido = true,
            DadosValidos = true,
            Mensagem = "CNH validada com sucesso."
        };

        // Act
        string json = gerador.Gerar(resposta);

        // Assert
        Assert.Contains("\"DocumentoReconhecido\":true", json);
        Assert.Contains("\"DadosValidos\":true", json);
        Assert.Contains("CNH validada com sucesso.", json);
    }
}