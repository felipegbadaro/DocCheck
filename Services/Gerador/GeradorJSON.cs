using System.Text.Json;
using ValidacaoCNH.Models;

namespace ValidacaoCNH.Services.Gerador;

public class GeradorJSON
{
    public string Gerar(RespostaCNH resposta)
    {
        return JsonSerializer.Serialize(resposta);
    }
}