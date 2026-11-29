using System.Globalization;
using System.Text.RegularExpressions;
using ValidacaoCNH.Models;

namespace ValidacaoCNH.Services;

public class ValidadorCnh
{
    private const float ConfiancaMinima = 0.80f;

    private static readonly HashSet<string> CategoriasPermitidas = new()
    {
        "ACC", "A", "B", "C", "D", "E",
        "AB", "AC", "AD", "AE"
    };

    // DOC-5: valida os campos extraídos e define o status da análise.
    public void Validar(ResultadoAnaliseDocumento resultado)
    {
        ArgumentNullException.ThrowIfNull(resultado);

        resultado.Motivos.Clear();

        if (!resultado.DocumentoReconhecido)
        {
            resultado.Status = "invalido";
            resultado.Motivos.Add("Documento não reconhecido como CNH.");
            resultado.Mensagem = "Não foi possível identificar uma CNH. Verifique o documento enviado.";
            return;
        }

        // Uma leitura ausente ou com pouca confiança requer conferência.
        VerificarLeitura("Nome", resultado.Nome, resultado.ConfiancaNome, resultado.Motivos);
        VerificarLeitura("CPF", resultado.CPF, resultado.ConfiancaCPF, resultado.Motivos);
        VerificarLeitura("Nascimento", resultado.DataNascimento, resultado.ConfiancaDataNascimento, resultado.Motivos);
        VerificarLeitura("Registro", resultado.NumeroRegistro, resultado.ConfiancaNumeroRegistro, resultado.Motivos);
        VerificarLeitura("Validade", resultado.Validade, resultado.ConfiancaValidade, resultado.Motivos);
        VerificarLeitura("Categoria", resultado.Categoria, resultado.ConfiancaCategoria, resultado.Motivos);

        bool leituraInconclusiva = resultado.Motivos.Count > 0;
        bool dadosInvalidos = false;

        string cpf = ApenasDigitos(resultado.CPF);
        if (cpf.Length > 0 && !ValidarCPF(cpf))
        {
            resultado.Motivos.Add("CPF com dígitos verificadores inválidos.");
            dadosInvalidos = true;
        }

        string registro = ApenasDigitos(resultado.NumeroRegistro);
        if (registro.Length > 0 && registro.Length != 11)
        {
            resultado.Motivos.Add("Número de registro não possui 11 dígitos.");
            dadosInvalidos = true;
        }

        DateOnly hoje = DateOnly.FromDateTime(DateTime.Today);

        if (!string.IsNullOrWhiteSpace(resultado.DataNascimento))
        {
            if (!TentarData(resultado.DataNascimento, out DateOnly nascimento))
            {
                resultado.Motivos.Add("Data de nascimento inválida.");
                dadosInvalidos = true;
            }
            else if (nascimento > hoje.AddYears(-18))
            {
                resultado.Motivos.Add("Idade inferior a 18 anos.");
                dadosInvalidos = true;
            }
        }

        if (!string.IsNullOrWhiteSpace(resultado.Validade))
        {
            if (!TentarData(resultado.Validade, out DateOnly validade))
            {
                resultado.Motivos.Add("Data de validade inválida.");
                dadosInvalidos = true;
            }
            else if (validade < hoje)
            {
                resultado.Motivos.Add("CNH vencida.");
                dadosInvalidos = true;
            }
        }

        if (!string.IsNullOrWhiteSpace(resultado.Categoria) &&
            !CategoriasPermitidas.Contains(resultado.Categoria.Trim().ToUpperInvariant()))
        {
            resultado.Motivos.Add("Categoria da habilitação não reconhecida.");
            dadosInvalidos = true;
        }

        if (registro.Length == 11)
        {
            bool? registroValido = ValidarNumeroRegistro(registro);

            if (registroValido == false)
            {
                resultado.Motivos.Add("Número de registro com dígitos verificadores inválidos.");
                dadosInvalidos = true;
            }
            else if (registroValido == null)
            {
                resultado.Motivos.Add("Número de registro requer verificação manual.");
                leituraInconclusiva = true;
            }
        }

        // Não aprova campos ausentes ou com confiança insuficiente.
        // Caso a leitura seja inconclusiva, evita afirmar invalidade com base em OCR incerto.
        if (leituraInconclusiva)
        {
            resultado.Status = "revisao_manual";
            resultado.Mensagem = "CNH reconhecida. Existem pendências na validação.";
        }
        else if (dadosInvalidos)
        {
            resultado.Status = "invalido";
            resultado.Mensagem = "CNH reconhecida. Foram encontradas inconsistências nos dados.";
        }
        else
        {
            resultado.Status = "valido";
            resultado.Mensagem = "Dados da CNH aprovados nas verificações implementadas.";
        }
    }

    private static void VerificarLeitura(
        string nomeCampo,
        string valor,
        float confianca,
        List<string> motivos)
    {
        if (string.IsNullOrWhiteSpace(valor))
        {
            motivos.Add(nomeCampo == "Validade"
                ? "Validade não reconhecida."
                : $"{nomeCampo} não reconhecido.");
        }
        else if (confianca < ConfiancaMinima)
        {
            motivos.Add($"{nomeCampo} com baixa confiança no OCR.");
        }
    }

    private static string ApenasDigitos(string texto)
    {
        return Regex.Replace(texto ?? "", @"\D", "");
    }

    public static bool ValidarCPF(string cpf)
    {
        cpf = ApenasDigitos(cpf);

        if (cpf.Length != 11 || cpf.Distinct().Count() == 1)
            return false;

        for (int tamanho = 9; tamanho <= 10; tamanho++)
        {
            int soma = 0;

            for (int i = 0; i < tamanho; i++)
                soma += (cpf[i] - '0') * (tamanho + 1 - i);

            int digito = (soma * 10) % 11;

            if (digito == 10)
                digito = 0;

            if (digito != cpf[tamanho] - '0')
                return false;
        }

        return true;
    }

    // Aceita datas em dd/MM/yyyy ou yyyy-MM-dd.
    private static bool TentarData(string texto, out DateOnly data)
    {
        return DateOnly.TryParseExact(
            texto,
            new[] { "dd/MM/yyyy", "yyyy-MM-dd" },
            CultureInfo.InvariantCulture,
            DateTimeStyles.None,
            out data);
    }

    // Mantido sem mudanças: a regra do número de registro ainda requer
    // verificação independente e testes, especialmente nos casos especiais.
    // null representa um resultado inconclusivo.
    public static bool? ValidarNumeroRegistro(string registro)
    {
        registro = ApenasDigitos(registro);

        if (registro.Length != 11 || registro.Distinct().Count() == 1)
            return false;

        int soma1 = 0;
        int soma2 = 0;

        for (int i = 0; i < 9; i++)
        {
            int digito = registro[i] - '0';
            soma1 += digito * (9 - i);
            soma2 += digito * (i + 1);
        }

        int resto1 = soma1 % 11;
        int resto2 = soma2 % 11;
        int primeiroVerificador = resto1 == 10 ? 0 : resto1;
        int desconto = resto1 == 10 ? 2 : 0;

        if (desconto == 2 && (resto2 < 2 || resto2 == 10))
            return null;

        int segundoVerificador = resto2 == 10 ? 0 : resto2 - desconto;

        return primeiroVerificador == registro[9] - '0' &&
               segundoVerificador == registro[10] - '0';
    }
}
