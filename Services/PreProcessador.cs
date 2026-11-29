using OpenCvSharp; //processamento de imagem

namespace ValidacaoCNH.Services; //organiza os codigos em grupo

public class PreProcessador //essa classe vai ser responsavel por pre-processar a imagem, ou seja, preparar a imagem para o reconhecimento do documento
{
    private const int LarguraDocumento = 869;
    private const int AlturaDocumento = 630;

    private readonly Depurador depurador; //depurador é uma verificaçao intermediaria para que seja possivel verificar se a imagem esta sendo processada corretamente

    public PreProcessador(Depurador depurador) //construtor da classe PreProcessador, que recebe um objeto do tipo Depurador como parametro
    {
        this.depurador = depurador;
    }

    public (Mat imagemProcessada,Mat imagemCinza,bool perspectivaCorrigida) Processar(byte[] dadosImagem, int grausRotacao = 0)
    {
        
        string idRequisicao = Guid.NewGuid().ToString("N"); //gera um id unico para cada requisicao, que vai ser usado para salvar as imagens intermediarias no depurador

        // Decodifica os bytes recebidos pelo OpenCV
        using Mat imagemOriginal = Cv2.ImDecode(dadosImagem,ImreadModes.Color);

        if (imagemOriginal.Empty()) //verifica se a imagem foi carregada corretamente, se nao foi, lança uma exceçao
        {
            throw new ArgumentException("Não foi possível decodificar a imagem.");
        }

        using Mat imagemRotacionada = Rotacionar(imagemOriginal,grausRotacao);
        using Mat imagemRedimensionada = Redimensionar(imagemRotacionada);
        using Mat imagemCinza = new Mat();

        Cv2.CvtColor(imagemRedimensionada,imagemCinza,ColorConversionCodes.BGR2GRAY); //converte a imagem para CINZA

        // variavel para armazenar a imagem sem ruido, que sera usada para melhorar o contraste locall
        using Mat imagemSemRuido = new Mat();

        Cv2.BilateralFilter(imagemCinza,imagemSemRuido,7,50,50); //remove ruido usando um filtro bilateral

        // variavel que vai armazenar a imagem processada.
        using Mat imagemProcessada = new Mat();

        using var clahe = Cv2.CreateCLAHE(clipLimit: 2.0,tileGridSize: new Size(8, 8)); //algoritmo que melhora o contraste da imagem.

        clahe.Apply(imagemSemRuido,imagemProcessada); //aplica o algoritmo de contraste.

        // variavel que vai corrigir a perspectiva
        var resultado = CorrigirPerspectiva(imagemProcessada,imagemCinza);

        try
        {
            using (resultado.imagemBordas) 
            using (resultado.imagemContornoDetectado)
            {
                // Salva as etapas intermediárias para depuraçao
                depurador.SalvarImagens(idRequisicao,imagemRedimensionada,imagemCinza,imagemSemRuido,imagemProcessada,
                    resultado.imagemBordas,resultado.imagemContornoDetectado,resultado.imagemProcessada);
            }

            // Devolve as imagens para o restante do sistema
            return (resultado.imagemProcessada,resultado.imagemCinza,resultado.perspectivaCorrigida);
        }
        catch
        {
            resultado.imagemProcessada.Dispose();
            resultado.imagemCinza.Dispose();

            throw; 
        }
    }

    private Mat Redimensionar(Mat imagem)
    {
        int maiorDimensao = Math.Max(imagem.Width,imagem.Height); // variavel para pegar a maior dimensao do documento

       
        if (maiorDimensao <= 1600)
        {
            return imagem.Clone();
        }

        double escala = 1600.0 / maiorDimensao; 

        int novaLargura = Math.Max(1,(int)(imagem.Width * escala));
        int novaAltura = Math.Max(1,(int)(imagem.Height * escala));


        Mat imagemRedimensionada = new Mat();

        Cv2.Resize(imagem,imagemRedimensionada,new Size(novaLargura, novaAltura),0,0,InterpolationFlags.Area);

        return imagemRedimensionada;
    }

    private (Mat imagemProcessada,Mat imagemCinza,Mat imagemBordas,Mat imagemContornoDetectado,bool perspectivaCorrigida) CorrigirPerspectiva(Mat imagemProcessada,Mat imagemCinza)
    {
       
        using Mat imagemDesfocada = new Mat();

        Cv2.GaussianBlur(imagemProcessada,imagemDesfocada,new Size(5, 5),0);  // Aplica desfoque

        Mat imagemBordas = new Mat();

        Mat? imagemContornoDetectado = null;
        Mat? imagemProcessadaCorrigida = null;
        Mat? imagemCinzaCorrigida = null;

        try
        {
            // Detecta as bordas
            Cv2.Canny(imagemDesfocada,imagemBordas,50,150);

            using Mat kernel = Cv2.GetStructuringElement(MorphShapes.Rect,new Size(3, 3));// Une pequenas interrupções nas bordas

            Cv2.Dilate(imagemBordas,imagemBordas,kernel);

            Cv2.FindContours(imagemBordas,out Point[][] contornos,out _,RetrievalModes.External,ContourApproximationModes.ApproxSimple);

            // Ordena os contornos pela maior área
            var contornosOrdenados = contornos.OrderByDescending(c => Cv2.ContourArea(c)).ToList();

            Point[]? cantosDocumento = null;

            double areaImagem =(double)imagemProcessada.Width *imagemProcessada.Height;

            // Procura um quadrilátero com formato de CNH
            foreach (Point[] contorno in contornosOrdenados)
            {
                double perimetro = Cv2.ArcLength(contorno,true);

                if (perimetro <= 0)
                {
                    continue;
                }

                // Simplifica pequenas irregularidades do contorno
                Point[] aproximacao = Cv2.ApproxPolyDP(contorno,0.035 * perimetro,true);

                
                if (aproximacao.Length != 4)
                {
                    continue;
                }

                // Rejeita quadriláteros não convexos
                if (!Cv2.IsContourConvex(aproximacao))
                {
                    continue;
                }

                double area = Cv2.ContourArea(aproximacao);

                if (area < areaImagem * 0.15 || area > areaImagem * 0.95)
                {
                    continue;
                }

                // Evita selecionar a borda da própria fotografia
                Rect limites = Cv2.BoundingRect(aproximacao);

                int margemX = Math.Max(2,(int)(imagemProcessada.Width * 0.01));

                int margemY = Math.Max(2,(int)(imagemProcessada.Height * 0.01));

                bool tocaBorda = limites.X <= margemX ||limites.Y <= margemY ||limites.Right >= imagemProcessada.Width - margemX 
                    ||limites.Bottom >= imagemProcessada.Height - margemY;

                if (tocaBorda)
                {
                    continue;
                }

                // Organiza os quatro cantos
                Point2f[] cantos = OrdenarCantos(aproximacao);

                // Calcula as dimensões aproximadas
                double largura = Math.Max(Distancia(cantos[0], cantos[1]),Distancia(cantos[3], cantos[2]));

                double altura = Math.Max(Distancia(cantos[0], cantos[3]),Distancia(cantos[1], cantos[2]));

                if (largura <= 0 || altura <= 0)
                {
                    continue;
                }

                // Verifica a proporção independentemente da orientação
                double proporcao = Math.Max(largura, altura) / Math.Min(largura, altura);


                if (proporcao < 1.15 || proporcao > 2.10)
                {
                    continue;
                }

                // Encontrou um candidato compatível com a CNH
                cantosDocumento = aproximacao;
                break;
            }

            // Cria uma cópia para visualizar os contornos
            imagemContornoDetectado = imagemProcessada.Clone();

            if (cantosDocumento == null)
            {
                imagemProcessadaCorrigida = imagemProcessada.Clone();
                imagemCinzaCorrigida = imagemCinza.Clone();

                return (imagemProcessadaCorrigida,imagemCinzaCorrigida,imagemBordas,imagemContornoDetectado,false);
            }

            // Desenha os quatro lados do documento
            for (int i = 0; i < 4; i++)
            {
                Cv2.Line(imagemContornoDetectado,cantosDocumento[i],cantosDocumento[(i + 1) % 4],Scalar.White,3);
            }

            // Organiza os cantos na ordem correta
            Point2f[] cantosOrdenados = OrdenarCantos(cantosDocumento);

            // Calcula largura e altura do documento
            double larguraDocumento = Math.Max(Distancia(cantosOrdenados[0], cantosOrdenados[1]),Distancia(cantosOrdenados[3], cantosOrdenados[2]));
            double alturaDocumento = Math.Max(Distancia(cantosOrdenados[0], cantosOrdenados[3]),Distancia(cantosOrdenados[1], cantosOrdenados[2]));


            // Se o quadrilátero estiver vertical, gira para o horizontal
            if (alturaDocumento > larguraDocumento)
            {
                cantosOrdenados = new Point2f[]
                {
                    cantosOrdenados[3],
                    cantosOrdenados[0],
                    cantosOrdenados[1],
                    cantosOrdenados[2]
                };
            }

            // Define os quatro cantos da imagem de destino
            Point2f[] cantosDestino =
            {
                new Point2f(0, 0),
                new Point2f(LarguraDocumento - 1, 0),
                new Point2f(
                    LarguraDocumento - 1,
                    AlturaDocumento - 1
                ),
                new Point2f(0, AlturaDocumento - 1)
            };

            // Calcula a transformação de perspectiva
            using Mat transformacao = Cv2.GetPerspectiveTransform(cantosOrdenados,cantosDestino);


            // Corrige a perspectiva da imagem processada
            imagemProcessadaCorrigida = new Mat();

            Cv2.WarpPerspective(imagemProcessada,imagemProcessadaCorrigida,transformacao,new Size(LarguraDocumento, AlturaDocumento),
                InterpolationFlags.Linear,BorderTypes.Constant,Scalar.Black);

            // Aplica a mesma transformação na imagem cinza
            imagemCinzaCorrigida = new Mat();

            Cv2.WarpPerspective(imagemCinza,imagemCinzaCorrigida,transformacao,
                new Size(LarguraDocumento, AlturaDocumento),InterpolationFlags.Linear,BorderTypes.Constant,Scalar.Black);

            return (
                imagemProcessadaCorrigida,
                imagemCinzaCorrigida,
                imagemBordas,
                imagemContornoDetectado,
                true
            );
        }
        catch
        {
            // Descarta imagens caso ocorra algum erro
            imagemBordas.Dispose();
            imagemContornoDetectado?.Dispose();
            imagemProcessadaCorrigida?.Dispose();
            imagemCinzaCorrigida?.Dispose();

            throw;
        }
    }

    private Point2f[] OrdenarCantos(Point[] pontos)
    {
        // Soma das coordenadas
        Point superiorEsquerdo = pontos
            .OrderBy(p => p.X + p.Y)
            .First();

        Point inferiorDireito = pontos
            .OrderByDescending(p => p.X + p.Y)
            .First();

        // Diferença entre Y e X
        Point superiorDireito = pontos
            .OrderBy(p => p.Y - p.X)
            .First();

        Point inferiorEsquerdo = pontos
            .OrderByDescending(p => p.Y - p.X)
            .First();

        Point[] cantos =
        {
            superiorEsquerdo,
            superiorDireito,
            inferiorDireito,
            inferiorEsquerdo
        };

        // Evita que um mesmo ponto seja escolhido duas vezes
        if (cantos.Distinct().Count() != 4)
        {
            throw new InvalidOperationException("Não foi possível ordenar os quatro cantos.");
        }

        return cantos
            .Select(p => new Point2f(p.X, p.Y)).ToArray();
    }

    private double Distancia(Point2f ponto1, Point2f ponto2)
    {
        double diferencaX = ponto2.X - ponto1.X;
        double diferencaY = ponto2.Y - ponto1.Y;

        return Math.Sqrt(diferencaX * diferencaX + diferencaY * diferencaY);
    }

    public Mat Rotacionar(Mat imagem, int graus)
    {
        // Verifica se a imagem recebida é válida
        if (imagem == null || imagem.Empty())
        {
            throw new ArgumentException(
                "A imagem recebida está vazia."
            );
        }

        // Executa a rotação solicitada
        switch (graus)
        {
            case 0:
                return imagem.Clone();

            case 90:
                Mat imagem90 = new Mat();

                Cv2.Rotate(
                    imagem,
                    imagem90,
                    RotateFlags.Rotate90Clockwise
                );

                return imagem90;

            case 180:
                Mat imagem180 = new Mat();

                Cv2.Rotate(
                    imagem,
                    imagem180,
                    RotateFlags.Rotate180
                );

                return imagem180;

            case 270:
                Mat imagem270 = new Mat();

                Cv2.Rotate(
                    imagem,
                    imagem270,
                    RotateFlags.Rotate90Counterclockwise
                );

                return imagem270;

            default:
                throw new ArgumentException(
                    "O ângulo deve ser 0, 90, 180 ou 270 graus."
                );
        }
    }
}
