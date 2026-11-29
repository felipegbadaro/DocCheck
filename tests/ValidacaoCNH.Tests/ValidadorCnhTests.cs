
using ValidacaoCNH.Models;
using ValidacaoCNH.Services;
using Xunit;

namespace ValidacaoCNH.Tests;

public class ValidadorCnhTests
{
    // Cria dados fictícios para testar o validador
    private static ResultadoAnaliseDocumento CriarDocumento()
    {
        return new ResultadoAnaliseDocumento
        {
            DocumentoReconhecido = true,
            Nome = "TESTE DA SILVA",
            CPF = "52998224725",
            DataNascimento = "1990-01-01",
            NumeroRegistro = "06472581976",
            Validade = "2099-12-31",
            Categoria = "B",

            ConfiancaNome = 0.95f,
            ConfiancaCPF = 0.95f,
            ConfiancaDataNascimento = 0.95f,
            ConfiancaNumeroRegistro = 0.95f,
            ConfiancaValidade = 0.95f,
            ConfiancaCategoria = 0.95f
        };
    }

    // DOC-5: testes da validação matemática do CPF
    [Theory]
    [InlineData("52998224725", true)]
    [InlineData("52998224726", false)]
    [InlineData("11111111111", false)]
    [InlineData("123456789", false)]
    [InlineData("529.982.247-25", true)]
    public void ValidarCPF_DeveIdentificarCpfValidoOuInvalido(
        string cpf,
        bool resultadoEsperado)
    {
        bool resultado = ValidadorCnh.ValidarCPF(cpf);

        Assert.Equal(resultadoEsperado, resultado);
    }

    [Fact]
    public void DocumentoComDadosConsistentes_DeveSerValido()
    {
        var documento = CriarDocumento();
        var validador = new ValidadorCnh();

        validador.Validar(documento);

        Assert.Equal("valido", documento.Status);
        Assert.Empty(documento.Motivos);
    }

    [Fact]
    public void DocumentoComCpfIncorreto_DeveSerInvalido()
    {
        var documento = CriarDocumento();
        documento.CPF = "52998224726";

        var validador = new ValidadorCnh();
        validador.Validar(documento);

        Assert.Equal("invalido", documento.Status);
        Assert.Contains(
            "CPF com dígitos verificadores inválidos.",
            documento.Motivos
        );
    }

    [Fact]
    public void DocumentoComBaixaConfianca_DeveExigirRevisao()
    {
        var documento = CriarDocumento();
        documento.ConfiancaNome = 0.40f;

        var validador = new ValidadorCnh();
        validador.Validar(documento);

        Assert.Equal("revisao_manual", documento.Status);
        Assert.Contains(
            "Nome com baixa confiança no OCR.",
            documento.Motivos
        );
    }

    [Fact]
    public void DocumentoComIdadeInferiorA18_DeveSerInvalido()
    {
        var documento = CriarDocumento();
        documento.DataNascimento = "2020-01-01";

        var validador = new ValidadorCnh();
        validador.Validar(documento);

        Assert.Equal("invalido", documento.Status);
        Assert.Contains(
            "Idade inferior a 18 anos.",
            documento.Motivos
        );
    }

    [Fact]
    public void DocumentoComCnhVencida_DeveSerInvalido()
    {
        var documento = CriarDocumento();
        documento.Validade = "2020-01-01";

        var validador = new ValidadorCnh();
        validador.Validar(documento);

        Assert.Equal("invalido", documento.Status);
        Assert.Contains(
            "CNH vencida.",
            documento.Motivos
        );
    }

    [Fact]
    public void DocumentoComCategoriaInvalida_DeveSerInvalido()
    {
        var documento = CriarDocumento();
        documento.Categoria = "XYZ";

        var validador = new ValidadorCnh();
        validador.Validar(documento);

        Assert.Equal("invalido", documento.Status);
        Assert.Contains(
            "Categoria da habilitação não reconhecida.",
            documento.Motivos
        );
    }
}
