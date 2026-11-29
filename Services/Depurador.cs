
using Microsoft.Extensions.Options;
using OpenCvSharp;

namespace ValidacaoCNH.Services;

public class Depurador
{
    private readonly string? pastaDebug;

    public Depurador(IOptions<DocCheckOpcoes> opcoes)
    {
        pastaDebug = opcoes.Value.PastaDebug;
    }

    public void SalvarImagens(
        string idRequisicao,
        Mat imagemOriginalRedimensionada,
        Mat imagemCinza,
        Mat imagemSemRuido,
        Mat imagemContraste,
        Mat imagemBordas,
        Mat imagemContornoDetectado,
        Mat imagemRecortadaCorrigida)
    {
        // Não salva arquivos quando a depuração está desativada
        if (string.IsNullOrWhiteSpace(pastaDebug))
            return;

        // Cria uma pasta específica para cada requisição
        string pastaRequisicao = Path.Combine(
            pastaDebug,
            idRequisicao
        );

        Directory.CreateDirectory(pastaRequisicao);

        // Salva as sete etapas do processamento
        Salvar(imagemOriginalRedimensionada, pastaRequisicao, "01_original_redimensionada.png");
        Salvar(imagemCinza, pastaRequisicao, "02_cinza.png");
        Salvar(imagemSemRuido, pastaRequisicao, "03_sem_ruido.png");
        Salvar(imagemContraste, pastaRequisicao, "04_contraste.png");
        Salvar(imagemBordas, pastaRequisicao, "05_bordas.png");
        Salvar(imagemContornoDetectado, pastaRequisicao, "06_contorno_detectado.png");
        Salvar(imagemRecortadaCorrigida, pastaRequisicao, "07_recortada_e_corrigida.png");
    }

    private void Salvar(Mat imagem, string pasta, string nomeArquivo)
    {
        if (imagem == null || imagem.Empty())
            throw new ArgumentException($"A imagem {nomeArquivo} está vazia.");

        string caminho = Path.Combine(pasta, nomeArquivo);

        if (!Cv2.ImWrite(caminho, imagem))
            throw new IOException($"Não foi possível salvar a imagem: {nomeArquivo}");
    }

    // Salva uma imagem adicional de diagnóstico
    public string? SalvarImagemDiagnostico(
        Mat imagem,
        string nomeArquivo)
    {
        // Não salva arquivos quando a depuração está desativada
        if (string.IsNullOrWhiteSpace(pastaDebug))
            return null;

        if (imagem == null || imagem.Empty())
            throw new ArgumentException(
                "A imagem de diagnóstico está vazia."
            );

        // Impede que o nome do arquivo contenha caminhos externos
        if (string.IsNullOrWhiteSpace(nomeArquivo) ||
            Path.GetFileName(nomeArquivo) != nomeArquivo)
        {
            throw new ArgumentException(
                "O nome do arquivo é inválido."
            );
        }

        // Cria uma pasta específica para o diagnóstico
        string pastaRequisicao = Path.Combine(
            pastaDebug,
            $"comparacao_{Guid.NewGuid():N}"
        );

        Directory.CreateDirectory(pastaRequisicao);

        string caminho = Path.Combine(
            pastaRequisicao,
            nomeArquivo
        );

        if (!Cv2.ImWrite(caminho, imagem))
            throw new IOException(
                $"Não foi possível salvar a imagem: {nomeArquivo}"
            );

        return caminho;
    }

}

