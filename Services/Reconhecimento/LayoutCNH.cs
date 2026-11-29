
using OpenCvSharp;

namespace ValidacaoCNH.Services.Reconhecimento;

public class LayoutCNH
{
    // Dimensões da imagem de referência
    public const int LarguraReferencia = 1968;
    public const int AlturaReferencia = 1420;

    // Coordenadas dos campos na CNH de referência
    // Cada região contém o texto que será extraído pelo OCR

    // Nome completo do titular
    public Rect Nome => new Rect(
        355, 393, 1180, 57
    );

    // CPF do titular
    public Rect CPF => new Rect(
        910, 833, 335, 58
    );

    // Data de nascimento
    public Rect Nascimento => new Rect(
        895, 506, 220, 58
    );

    // Número de registro
    public Rect Registro => new Rect(
        1300, 833, 325, 58
    );

    // Data de validade
    public Rect Validade => new Rect(
        1270, 613, 275, 57
    );

    // Categoria de habilitação
    public Rect Categoria => new Rect(
        1720, 833, 170, 58
    );

    // Verifica se a imagem possui as dimensões da referência
    public void ValidarDimensoes(Mat imagem)
    {
        if (imagem.Empty())
        {
            throw new ArgumentException(
                "A imagem da CNH está vazia."
            );
        }

        if (imagem.Width != LarguraReferencia ||
            imagem.Height != AlturaReferencia)
        {
            throw new ArgumentException(
                "As dimensões da CNH não correspondem à referência."
            );
        }
    }

    // Recorta um campo utilizando as coordenadas da referência
    public Mat RecortarCampo(Mat imagem, Rect regiao)
    {
        ValidarDimensoes(imagem);

        if (regiao.X < 0 ||
            regiao.Y < 0 ||
            regiao.Width <= 0 ||
            regiao.Height <= 0 ||
            regiao.Right > imagem.Width ||
            regiao.Bottom > imagem.Height)
        {
            throw new ArgumentException(
                "O campo está fora dos limites da imagem."
            );
        }

        // Retorna uma cópia independente da região
        using Mat recorte = new Mat(imagem, regiao);

        return recorte.Clone();
    }

    // Recorta o campo com uma margem adicional para compensar
    // pequenas diferenças de alinhamento da CNH
    public Mat RecortarCampoComMargem(
        Mat imagem,
        Rect regiao,
        int margemX = 8,
        int margemY = 6)
    {
        ValidarDimensoes(imagem);

        // Impede que as margens ultrapassem os limites da imagem
        int x = Math.Max(0, regiao.X - margemX);
        int y = Math.Max(0, regiao.Y - margemY);

        int direita = Math.Min(
            imagem.Width,
            regiao.Right + margemX
        );

        int inferior = Math.Min(
            imagem.Height,
            regiao.Bottom + margemY
        );

        Rect regiaoAmpliada = new Rect(
            x,
            y,
            direita - x,
            inferior - y
        );

        // Retorna uma cópia independente do campo ampliado
        return RecortarCampo(imagem, regiaoAmpliada);
    }

}
