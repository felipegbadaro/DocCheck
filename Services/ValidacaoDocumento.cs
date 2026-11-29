
using PDFtoImage;
using SkiaSharp;
using Microsoft.AspNetCore.Components.Forms;
using Microsoft.AspNetCore.Http;
using System.Runtime.Versioning;

namespace ValidacaoCNH.Services;
[SupportedOSPlatform("windows")]

public class ValidacaoDocumento
{
    private const long TamanhoMaximo = 10 * 1024 * 1024; // 10 MG

    // Valida arquivos enviados pela interface
    public async Task<byte[]?> ValidarEConverterAsync(IBrowserFile arquivo)
    {
        if (arquivo == null || arquivo.Size == 0 || arquivo.Size > TamanhoMaximo)
        {
            return null;
        }
        
        using var arquivoNaMemoria = new MemoryStream(); // cria um espaço na memoria RAM.

        await arquivo.OpenReadStream(TamanhoMaximo).CopyToAsync(arquivoNaMemoria); // copia o arquivo para a memoria RAM.

        return ConverterArquivo(arquivoNaMemoria.ToArray(),arquivo.Name,arquivo.ContentType); 
    }

    // Valida arquivos enviados pelo endpoint HTTP
    public async Task<byte[]?> ValidarEConverterAsync(IFormFile arquivo)
    {
        if (arquivo == null || arquivo.Length == 0 || arquivo.Length > TamanhoMaximo)
        {
            return null;
        }

        // Lê o arquivo recebido pela API
        using var arquivoNaMemoria = new MemoryStream();

        await arquivo.CopyToAsync(arquivoNaMemoria);

        if (arquivoNaMemoria.Length > TamanhoMaximo)
        {
            return null;
        }

        return ConverterArquivo(arquivoNaMemoria.ToArray(),arquivo.FileName,arquivo.ContentType);
    }

    private byte[]? ConverterArquivo(byte[] dadosArquivo,string nomeArquivo,string tipoConteudo)
    {
        
        if (dadosArquivo.Length == 0 || dadosArquivo.Length > TamanhoMaximo) // verifica se o tamanho do arquivo é válido ou se ele esta vazio
        {
            return null;
        }

        
        string extensao = Path.GetExtension(nomeArquivo).ToLowerInvariant(); //pega a extensão do arquivo e converte para minusculo


        if (extensao != ".jpg" && extensao != ".jpeg" && extensao != ".png" && extensao != ".pdf")
        {
            return null;
        }

       
        bool tipoValido = false;

        if (extensao == ".jpg" || extensao == ".jpeg")
        {
            tipoValido = tipoConteudo == "image/jpeg";
        }
        else if (extensao == ".png")
        {
            tipoValido = tipoConteudo == "image/png";
        }
        else if (extensao == ".pdf")
        {
            tipoValido = tipoConteudo == "application/pdf";
        }

        if (!tipoValido)
        {
            return null;
        }

        
        if (!AssinaturaValida(dadosArquivo, extensao)) //verifica se o arquivo é realmente do tipo que ele diz ser.
        {
            return null;
        }

       
        if (extensao != ".pdf") //se a extensão não for PDF, retorna os dados do arquivo sem conversão
        {
            return dadosArquivo;
        }

        
        try //tenta converter o PDF para PNG, caso não consiga, retorna null
        {
            using var arquivoPDF = new MemoryStream(dadosArquivo);

            using SKBitmap imagemPDF = Conversion.ToImage(arquivoPDF,page: 0);

            if (imagemPDF == null || imagemPDF.Width == 0 || imagemPDF.Height == 0)
            {
                return null;
            }

            // Converte a primeira página para PNG na memória ram
            using SKData dadosPNG = imagemPDF.Encode(SKEncodedImageFormat.Png,100);

            return dadosPNG?.ToArray(); //retorna a imagem convertida para PNG como array de bytes
        }

        catch (Exception ex) when (ex is ArgumentException || ex is InvalidOperationException || ex is IOException)
        {
         // PDF inválido ou impossível de converter
         return null;
        }
    }

    // Verifica se os bytes correspondem ao formato declarado
    private bool AssinaturaValida(byte[] dados,string extensao)
    {
        if (extensao == ".jpg" || extensao == ".jpeg")
        {
            // Assinatura JPEG: FF D8 FF
            return dados.Length >= 3 && dados[0] == 0xFF &&dados[1] == 0xD8 && dados[2] == 0xFF;
        }

        if (extensao == ".png")
        {
            // Assinatura PNG
            byte[] assinaturaPNG =
            {
                0x89, 0x50, 0x4E, 0x47,
                0x0D, 0x0A, 0x1A, 0x0A
            };

            return dados.Length >= assinaturaPNG.Length && dados.AsSpan(0, assinaturaPNG.Length).SequenceEqual(assinaturaPNG); 
            //retorna true se os primeiros bytes do arquivo forem iguais a assinatura do PNG
        }

        if (extensao == ".pdf")
        {
            // Assinatura PDF
            return dados.Length >= 5 && dados[0] == 0x25 && dados[1] == 0x50 && dados[2] == 0x44 &&dados[3] == 0x46 && dados[4] == 0x2D;
        }

        return false; // se a extensao nao for reconhecida, retorna false, ou seja AssinaturaValida = false
    }
}
