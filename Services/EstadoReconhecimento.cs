
namespace ValidacaoCNH.Services;

public enum EstadoReconhecimento
{
    NaoProcessado,

    // Não foram encontrados pontos suficientes nas imagens
    PontosNaoEncontrados,

    // Não existem correspondências suficientes após o filtro de Lowe
    CorrespondenciasInsuficientes,

    // O RANSAC não conseguiu calcular uma homografia
    HomografiaNaoEncontrada,

    // A homografia foi calculada
    HomografiaCalculada,

    // A homografia foi calculada, mas os inliers estão concentrados
    DistribuicaoEspacialInsuficiente,

    // Os inliers apresentam distribuição espacial pelo documento
    DistribuicaoEspacialAdequada
}
