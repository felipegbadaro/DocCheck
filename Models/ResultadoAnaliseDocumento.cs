namespace ValidacaoCNH.Models;

public class ResultadoAnaliseDocumento
{
    // Classificação do tipo de documento (DOC-3)
    // Não representa autenticidade ou validade dos dados.
    public string TipoDocumento { get; set; } = "desconhecido";
    public string MotivoRejeicao { get; set; } = "";

    // Resultado do reconhecimento da CNH
    public bool DocumentoReconhecido { get; set; }

    // Dados extraídos pelo OCR
    public string Nome { get; set; } = "";
    public string CPF { get; set; } = "";
    public string DataNascimento { get; set; } = "";

    // DOC-4: seis campos e confiança OCR (0 a 1)
    public string NumeroRegistro { get; set; } = "";
    public string Validade { get; set; } = "";
    public string Categoria { get; set; } = "";
    public float ConfiancaNome { get; set; }
    public float ConfiancaCPF { get; set; }
    public float ConfiancaDataNascimento { get; set; }
    public float ConfiancaNumeroRegistro { get; set; }
    public float ConfiancaValidade { get; set; }
    public float ConfiancaCategoria { get; set; }

    // Diagnósticos do reconhecimento ORB
    public int CorrespondenciasORB { get; set; }
    public int Inliers { get; set; }
    public double PontuacaoORB { get; set; }
    public int PontosReferencia { get; set; }
    public int PontosDocumento { get; set; }

    // Diagnósticos experimentais de imagem (não autenticam a CNH)
    public double? SimilaridadeEstrutural { get; set; }
    public double? NivelContraste { get; set; }
    public double? NitidezOriginal { get; set; }
    public double? NitidezProcessada { get; set; }
    public bool PerspectivaCorrigidaPeloPreProcessador { get; set; }

    // DOC-5: estado inicial da validação
public string Status { get; set; } = "revisao_manual";

// Justificativas da decisão
public List<string> Motivos { get; set; } = new();

    // Mensagem do processamento
    public string Mensagem { get; set; } = "";

    // DOC-6: tempo total de processamento da requisição em milissegundos
    // DOC-6: tempo total de processamento em milissegundos
[System.Text.Json.Serialization.JsonPropertyName("tempo_ms")]
public long TempoMs { get; set; }

}
