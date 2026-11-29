
namespace ValidacaoCNH.Models;

public class ResultadoValidacao
{
    public bool DocumentoReconhecido { get; set; }

    public bool DadosValidos { get; set; }

    public string Mensagem { get; set; } = string.Empty;
}
