using System.Diagnostics;
using ValidacaoCNH.Components;
using ValidacaoCNH.Services;
using ValidacaoCNH.Services.Gerador;

var builder = WebApplication.CreateBuilder(args);

builder.Services.AddRazorComponents()
    .AddInteractiveServerComponents();


// Registra os serviços
builder.Services.AddScoped<PreProcessador>();
builder.Services.AddScoped<ReconhecimentoCNH>();
builder.Services.AddScoped<Depurador>();
builder.Services.AddScoped<GeradorJSON>();
builder.Services.AddScoped<ReconhecimentoOCR>();
builder.Services.AddScoped<AnalisadorDocumento>();
builder.Services.AddScoped<ValidadorCnh>();
builder.Services.AddSingleton<ReconhecimentoRapidOCR>();

// Registra o serviço de validação somente no Windows
if (OperatingSystem.IsWindows())
{
    builder.Services.AddScoped<ValidacaoDocumento>();
}

// Configura as opções do DocCheck a partir do appsettings.json
builder.Services.Configure<DocCheckOpcoes>(
    builder.Configuration.GetSection("DocCheck")
);

var app = builder.Build();

if (!app.Environment.IsDevelopment())
{
    app.UseExceptionHandler("/Error", createScopeForErrors: true);
    app.UseHsts();
}

app.UseHttpsRedirection();
app.UseAntiforgery();

app.MapStaticAssets();

app.MapRazorComponents<App>()
    .AddInteractiveServerRenderMode();


if (OperatingSystem.IsWindows())
{
    RegistrarEndpointDocumentos();
}

[System.Runtime.Versioning.SupportedOSPlatform("windows")]
void RegistrarEndpointDocumentos()

{
    // Endpoint para receber e analisar documentos
    app.MapPost("/documents", async (
        HttpRequest requisicao,
        ValidacaoDocumento validador,
        AnalisadorDocumento analisador
    ) =>
    {
        // DOC-6: inicia a medição do tempo de processamento
        var cronometro = Stopwatch.StartNew();
        // Verifica se a requisição contém um formulário
        if (!requisicao.HasFormContentType)
        {
            return Results.BadRequest(
                new { erro = "Envie um arquivo multipart/form-data." }
            );
        }

        // Obtém o arquivo enviado
        var formulario = await requisicao.ReadFormAsync();
        var arquivo = formulario.Files.GetFile("arquivo");

        if (arquivo == null)
        {
            return Results.BadRequest(
                new { erro = "O campo 'arquivo' é obrigatório." }
            );
        }

        // Valida e converte o arquivo para imagem
        // Verifica se o processamento está sendo executado no Windows
if (!OperatingSystem.IsWindows())
{
    return Results.Problem(
        "O processamento de documentos requer Windows.",
        statusCode: 501
    );
}

// Valida e converte o arquivo para imagem
byte[]? dadosImagem =
    await validador.ValidarEConverterAsync(arquivo);

        if (dadosImagem == null)
        {
            return Results.BadRequest(
                new { erro = "Arquivo inválido ou não suportado." }
            );
        }

        
        // Executa o processamento da CNH
        var resultado = analisador.Analisar(dadosImagem);


        // DOC-5: classifica documentos não reconhecidos como CNH.
        // Garante que respostas antecipadas do analisador
        // também tenham status e justificativa.
        // DOC-5: preserva a revisão manual quando a análise é inconclusiva
        if (!resultado.DocumentoReconhecido && resultado.Status != "revisao_manual")
        {
            resultado.Status = "invalido";

            if (resultado.Motivos.Count == 0)
            {
                resultado.Motivos.Add(
                    "Documento não reconhecido como CNH."
                );
            }
        }


        // DOC-6: registra o tempo total de processamento
        cronometro.Stop();
        resultado.TempoMs = cronometro.ElapsedMilliseconds;

       
        // DOC-6: organiza os seis campos conforme o contrato JSON
        var resposta = new
        {
            tipo = resultado.TipoDocumento,

            campos = new
            {
                nome = new
                {
                    valor = resultado.Nome,
                    confianca = resultado.ConfiancaNome
                },

                cpf = new
                {
                    valor = resultado.CPF,
                    confianca = resultado.ConfiancaCPF
                },

                dataNascimento = new
                {
                    valor = resultado.DataNascimento,
                    confianca = resultado.ConfiancaDataNascimento
                },

                numeroRegistro = new
                {
                    valor = resultado.NumeroRegistro,
                    confianca = resultado.ConfiancaNumeroRegistro
                },

                validade = new
                {
                    valor = resultado.Validade,
                    confianca = resultado.ConfiancaValidade
                },

                categoria = new
                {
                    valor = resultado.Categoria,
                    confianca = resultado.ConfiancaCategoria
                }
            },

            // DOC-5: resultado das validações
            status = resultado.Status,
            motivos = resultado.Motivos,

            // DOC-6: mensagem que poderá aparecer no site
            mensagem = resultado.Mensagem,

            // DOC-3: pontuação atual do reconhecimento ORB
            pontuacaoORB = resultado.PontuacaoORB,

            // DOC-6: tempo total em milissegundos
            tempo_ms = resultado.TempoMs
        };

        // Devolve o resultado organizado em JSON
        return Results.Ok(resposta);


    });
}




app.Run();
