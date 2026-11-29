
using OpenCvSharp;
using System;
using System.Linq;

namespace ValidacaoCNH.Services.Reconhecimento;

public class AnaliseGeometrica
{
    public (int[] referencia, int[] documento) CalcularDistribuicaoInliers(
        Point2f[] pontosReferencia,
        Point2f[] pontosDocumento,
        Mat mascaraInliers,
        int larguraReferencia,
        int alturaReferencia,
        int larguraDocumento,
        int alturaDocumento)
    {
        if (pontosReferencia == null)
            throw new ArgumentNullException(nameof(pontosReferencia));

        if (pontosDocumento == null)
            throw new ArgumentNullException(nameof(pontosDocumento));

        if (mascaraInliers == null || mascaraInliers.Empty())
            throw new ArgumentException("A máscara de inliers está vazia.");

        if (larguraReferencia <= 0 || alturaReferencia <= 0 ||
            larguraDocumento <= 0 || alturaDocumento <= 0)
            throw new ArgumentException("As dimensões das imagens são inválidas.");

        if (pontosReferencia.Length != pontosDocumento.Length ||
            mascaraInliers.Total() != pontosReferencia.Length)
            throw new ArgumentException(
                "A quantidade de pontos não corresponde à máscara de inliers."
            );

        int[] distribuicaoReferencia = new int[9];
        int[] distribuicaoDocumento = new int[9];

        for (int i = 0; i < pontosReferencia.Length; i++)
        {
            if (mascaraInliers.At<byte>(i, 0) == 0)
                continue;

            Point2f pontoReferencia = pontosReferencia[i];
            Point2f pontoDocumento = pontosDocumento[i];

            int colunaReferencia = Math.Clamp(
                (int)(pontoReferencia.X / larguraReferencia * 3), 0, 2);

            int linhaReferencia = Math.Clamp(
                (int)(pontoReferencia.Y / alturaReferencia * 3), 0, 2);

            int colunaDocumento = Math.Clamp(
                (int)(pontoDocumento.X / larguraDocumento * 3), 0, 2);

            int linhaDocumento = Math.Clamp(
                (int)(pontoDocumento.Y / alturaDocumento * 3), 0, 2);

            distribuicaoReferencia[linhaReferencia * 3 + colunaReferencia]++;
            distribuicaoDocumento[linhaDocumento * 3 + colunaDocumento]++;
        }

        return (distribuicaoReferencia, distribuicaoDocumento);
    }

    public double CalcularCompatibilidadeDistribuicao(
        int[] distribuicaoReferencia,
        int[] distribuicaoDocumento)
    {
        ArgumentNullException.ThrowIfNull(distribuicaoReferencia);
        ArgumentNullException.ThrowIfNull(distribuicaoDocumento);

        if (distribuicaoReferencia.Length != 9 ||
            distribuicaoDocumento.Length != 9)
        {
            throw new ArgumentException(
                "As distribuições devem possuir exatamente 9 regiões."
            );
        }

        if (distribuicaoReferencia.Any(valor => valor < 0) ||
            distribuicaoDocumento.Any(valor => valor < 0))
        {
            throw new ArgumentException(
                "As distribuições não podem possuir valores negativos."
            );
        }

        int totalReferencia = distribuicaoReferencia.Sum();
        int totalDocumento = distribuicaoDocumento.Sum();

        if (totalReferencia == 0 || totalDocumento == 0)
            return 0;

        double compatibilidade = 0;

        for (int i = 0; i < 9; i++)
        {
            double proporcaoReferencia =
                (double)distribuicaoReferencia[i] / totalReferencia;

            double proporcaoDocumento =
                (double)distribuicaoDocumento[i] / totalDocumento;

            compatibilidade += Math.Min(
                proporcaoReferencia,
                proporcaoDocumento
            );
        }

        return compatibilidade * 100;
    }

    // Calcula a taxa de correspondência dos pontos por região da referência
    public double[] CalcularTaxaCorrespondenciaPorRegiao(
        KeyPoint[] pontosReferencia,
        Point2f[] pontosReferenciaFiltrados,
        Mat mascaraInliers,
        int larguraReferencia,
        int alturaReferencia)
    {
        ArgumentNullException.ThrowIfNull(pontosReferencia);
        ArgumentNullException.ThrowIfNull(pontosReferenciaFiltrados);

        if (mascaraInliers == null || mascaraInliers.Empty())
            throw new ArgumentException("A máscara de inliers está vazia.");

        if (larguraReferencia <= 0 || alturaReferencia <= 0)
            throw new ArgumentException("As dimensões da referência são inválidas.");

        if (mascaraInliers.Total() != pontosReferenciaFiltrados.Length)
            throw new ArgumentException(
                "A quantidade de pontos não corresponde à máscara de inliers."
            );

        int[] totalPontosPorRegiao = new int[9];
        int[] inliersPorRegiao = new int[9];

        // Conta todos os pontos ORB encontrados na referência
        foreach (KeyPoint ponto in pontosReferencia)
        {
            int coluna = Math.Clamp(
                (int)(ponto.Pt.X / larguraReferencia * 3), 0, 2);

            int linha = Math.Clamp(
                (int)(ponto.Pt.Y / alturaReferencia * 3), 0, 2);

            totalPontosPorRegiao[linha * 3 + coluna]++;
        }

        // Conta os inliers em cada região da referência
        for (int i = 0; i < pontosReferenciaFiltrados.Length; i++)
        {
            if (mascaraInliers.At<byte>(i, 0) == 0)
                continue;

            Point2f ponto = pontosReferenciaFiltrados[i];

            int coluna = Math.Clamp(
                (int)(ponto.X / larguraReferencia * 3), 0, 2);

            int linha = Math.Clamp(
                (int)(ponto.Y / alturaReferencia * 3), 0, 2);

            inliersPorRegiao[linha * 3 + coluna]++;
        }

        // Calcula a taxa de correspondência de cada região
        double[] taxas = new double[9];

        for (int i = 0; i < 9; i++)
        {
            if (totalPontosPorRegiao[i] == 0)
                continue;

            taxas[i] =
                (double)inliersPorRegiao[i] / totalPontosPorRegiao[i] * 100;
        }

        return taxas;
    }

    // Analisa a cobertura espacial dos inliers nas nove regiões
    public (int regioesComInliers, double coberturaPercentual,
            int maiorConcentracao, double concentracaoPercentual)
        CalcularCoberturaRegional(int[] distribuicaoInliers)
    {
        ArgumentNullException.ThrowIfNull(distribuicaoInliers);

        if (distribuicaoInliers.Length != 9)
        {
            throw new ArgumentException(
                "A distribuição deve possuir exatamente 9 regiões."
            );
        }

        if (distribuicaoInliers.Any(valor => valor < 0))
        {
            throw new ArgumentException(
                "A distribuição não pode possuir valores negativos."
            );
        }

        // Calcula a quantidade total de inliers
        int totalInliers = distribuicaoInliers.Sum();

        // Retorna valores zerados quando não existem inliers
        if (totalInliers == 0)
            return (0, 0, 0, 0);

        // Conta quantas regiões possuem pelo menos um inlier
        int regioesComInliers = distribuicaoInliers.Count(
            valor => valor > 0
        );

        // Identifica a região com maior concentração de inliers
        int maiorConcentracao = distribuicaoInliers.Max();

        // Calcula a porcentagem de cobertura das nove regiões
        double coberturaPercentual =
            (double)regioesComInliers / 9 * 100;

        // Calcula quanto os inliers estão concentrados
        // na região que possui a maior quantidade deles
        double concentracaoPercentual =
            (double)maiorConcentracao / totalInliers * 100;

        return (
            regioesComInliers,
            coberturaPercentual,
            maiorConcentracao,
            concentracaoPercentual
        );
    }
}
