# Falas por slide (geradas de slides/scripts/build_deck.py)

Os números marcados *provisional* na parte RNN mudam quando a reprodução terminar.

## 1. Can a network hear a heart murmur?

NOA (15 s). Boa tarde. Somos a Noa, a Telma e a Yunnie. O nosso problema: ouvir uma gravação do coração de uma criança e dizer se há sopro (Present), se não há (Absent), ou se nem o especialista conseguiu decidir (Unknown).
A onda vermelha ao fundo é real: 4 segundos de uma criança com sopro holossistólico, grau III/VI.
Vou falar do sinal e do protocolo; a Telma da CNN; a Yunnie da RNN; no fim comparamos os dois.

## 2. One label per child, and a missed murmur costs five times more

NOA (40 s). A tarefa é por paciente: cada criança tem até 4 gravações (uma por válvula) e uma só etiqueta.
As classes são desequilibradas: 74% Absent, 19% Present, 7% Unknown.
[clique] A métrica é a weighted accuracy da PhysioNet 2022: um Present vale 5, um Unknown 3, um Absent 1. Resultado: o Present, que é 19% das crianças, vale metade da nota. Falhar um sopro custa 5 vezes mais do que um falso alarme, como na clínica.
Por isso a accuracy engana: dizer sempre Absent dá 73% de accuracy mas WA 0.38. Dizer sempre Present dá 0.53 no teste. Esse é o chão.

## 3. A murmur is energy between the two heart sounds, below 800 Hz

NOA (50 s). Aqui está o que a rede vê. Em cima uma criança com sopro: entre S1 e S2 (zona sombreada, a sístole) a energia enche as bandas. Em baixo uma criança sem sopro: só as linhas finas de S1 e S2.
Escolhas e porquê:
1) Filtro passa-banda 25–800 Hz: os sons cardíacos e os sopros estão aqui; corta o zumbido da rede elétrica e o ruído de alta frequência.
2) Log-mel de 64 bandas com passo de 10 ms: a escala log comprime a dinâmica, a escala mel dá mais resolução às baixas frequências. Testámos MFCC: igual dentro do ruído (CV 0.785 vs 0.773).
3) Normalização por banda com estatísticas só do treino, para não haver fuga de informação.
4) Janelas de 4 s com passo de 2 s: entrada de tamanho fixo, 3 a 5 batimentos por janela, e muito mais exemplos (24 mil janelas de treino). Janelas de 6 s foram piores (0.748).
5) Etiqueta por gravação: se o sopro não foi ouvido naquela válvula, essa gravação treina como Absent.

## 4. Any valve can flag the child; the test decided nothing

NOA (60 s). Como passamos de janelas para uma previsão por criança, e como medimos.
Primeiro, a probabilidade de uma gravação é a média das suas janelas de 4 s. Depois, uma regra hierárquica sobre as válvulas: se alguma tem P(Present) acima de 0.40, a criança é Present; senão, se alguma tem P(Unknown) acima de 0.65, é Unknown; senão é Absent.
Porquê o máximo e não a média: o sopro pode ouvir-se só numa válvula. Este exemplo é real (previsões fora do fold): três válvulas parecem normais, só a tricúspide dispara com 0.79, e a regra apanha o sopro. Com a média, perdíamos esta criança. Testámos média e top-2 em validação cruzada: top-2 deu +0.01, dentro do ruído.
Em baixo, o protocolo. Dividimos por criança, estratificado pela etiqueta: 654 treino, 146 validação, 142 teste. Na auditoria encontrámos 70 crianças com dois IDs (foram a duas campanhas); agrupámo-las para nunca estarem em treino e teste.
Todas as escolhas (arquitetura, época, limiares, ensemble) foram feitas em validação ou em validação cruzada de 5 folds nos 800. O teste foi lido uma vez por modelo final. Normalização só com o treino, métrica igual ao código oficial, e modelos só com metadados não passam do trivial.
Agora a Telma apresenta a CNN.

## 5. Each idea was kept only if it beat the spread between seeds

TELMA (60 s). Cada linha é uma experiência, cada ponto uma seed. Só mantivemos uma ideia se a melhoria fosse maior do que a variação entre seeds.
Começámos com uma CNN 2D simples (4 blocos, 98 mil parâmetros): 0.749.
SpecAugment: durante o treino escondemos faixas de frequência e de tempo; o modelo não pode depender de um detalhe. Subiu pouco (0.759) mas reduziu a variação.
ResNet18 pré-treinada no ImageNet: 0.797. As features aprendidas em fotos (bordas, texturas) transferem para espectrogramas.
O que não ajudou: learning rate mais baixo e congelar camadas. Congelar 2 grupos teve uma seed boa, mas uma variação enorme (±0.027).
A seguir mudámos a ideia: o som é uma sequência, não uma foto. Uma CNN 1D com filtros só ao longo do tempo, vendo todas as bandas de uma vez: 0.782, com variação mínima e 6 vezes mais rápida do que a ResNet18.
Juntando uma GRU bidirecional por cima, o CRNN: 0.808, a melhor média.

## 6. Sound is a sequence: the CRNN wins with 51× fewer weights

TELMA (50 s). O modelo final da CNN, o CRNN.
A entrada é a janela log-mel, 64 bandas por 400 frames. Três blocos Conv1d: o filtro tem 5 frames (50 ms) e cobre todas as bandas; cada bloco tem BatchNorm, ReLU e max-pooling que divide o tempo por 2. No fim temos 50 passos de 80 ms com 128 features.
A CNN encontra padrões curtos; a GRU bidirecional lê esses padrões por ordem, nos dois sentidos, e por isso sabe onde está o som entre dois batimentos.
Comparação em baixo: o CRNN tem 219 mil parâmetros, 51 vezes menos do que a ResNet18 (11.2 milhões), não precisa de pré-treino, treina em 9 s por época contra 53 s, e tem a melhor média de validação.
Treino: cross-entropy com pesos inversos à frequência das classes, Adam lr 1e-3, weight decay 1e-4, batch 64, gradient clipping 1, early stopping com paciência 6 no WA de validação por paciente.

## 7. Three CRNNs averaged: errors lean to Present, on purpose

TELMA (50 s). Comparámos 5 ensembles na validação, definidos antes de ver os resultados. Cada seed erra de forma diferente, por isso a média das 3 CRNN é melhor do que qualquer uma sozinha: 0.824. Misturar arquiteturas (CRNN + ResNet18 + 1D CNN) não ajudou.
No teste, lido uma vez: WA 0.859, intervalo de confiança 95% por bootstrap de crianças 0.78–0.92.
Leitura da matriz (linhas = previsão, colunas = verdade): encontramos 28 de 29 Present. Os erros vão para o lado do Present (7 Absent previstos como Present): é de propósito, porque a métrica pesa um sopro falhado 5 vezes mais. Os limiares escolhidos na validação trocam falsos alarmes por quase nenhum sopro perdido.
O ponto fraco: Unknown, só 2 de 9. Unknown não é um som, é uma etiqueta de qualidade da gravação; essas crianças soam a Present ou a Absent.
Agora a Yunnie com a RNN.

## 8. Gates matter; the rest moved little

YUNNIE (80 s). Na RNN, a mesma janela log-mel é lida como uma sequência: 400 passos de 10 ms, cada passo um vetor de 64 bandas. Mudámos uma coisa de cada vez, com o mesmo protocolo da CNN (3 seeds, SpecAugment, gradient clipping).
Primeiro a célula. A RNN simples fica em 0.577, perto de dizer sempre Present (linha tracejada, 0.49). GRU e LSTM chegam a 0.78: cerca de +0.20, muito acima da variação entre seeds. Com 200 passos (frames juntos 2 a 2) dá o mesmo.
Diagnóstico: a loss de treino da RNN simples fica em 1.04, perto de ln 3 = 1.10, a loss de adivinhar. Mas ela decora 200 janelas, por isso o código está certo: o gradiente atravessa a mesma camada 400 vezes e desaparece (vanishing gradient). As portas da GRU e da LSTM guardam informação e gradiente.
Depois afinámos a GRU: bidirecional e duas camadas 0.790, dentro de um desvio padrão; média dos estados pior (0.761).
O que mais ajudou foi pôr convoluções à frente (0.809), igual ao CRNN da Telma (0.808). Mas aí é a mesma família da CNN, por isso o modelo final da parte RNN é só recorrente.

## 9. The final RNN: searched, pre-trained, tested once

YUNNIE (40 s). Para o modelo final não ficámos com hiperparâmetros fixos. Fizemos uma busca aleatória na validação: tipo de célula, tamanho, número de camadas, uni ou bidirecional, pooling e número de passos; 16 configurações mais a antiga, uma seed cada; as 4 melhores repetidas com 3 seeds.
Transfer learning: pré-treinámos a configuração escolhida na base PhysioNet/CinC 2016 (3240 gravações, normal/anormal, outra base) e afinámos no CirCor. Só fica se ganhar ao treino do zero na validação.
O final é um ensemble de 3 seeds, limiares na validação, estimativa honesta por validação cruzada, e o teste lido uma vez: [ler WA, IC e a matriz quando os números finais chegarem].
NOTA: números finais ainda em produção.

## 10. CV is the honest number: a tie within noise

NOA (40 s). Como ler os números. A validação (círculos vazios) é otimista: os limiares e a época foram escolhidos nesses 146 pacientes. Para medir esse viés usámos validação cruzada de 5 folds por criança: limiares escolhidos em 4 folds, aplicados ao 5.º. Dá ~0.77–0.78, cerca de 5 pontos abaixo. É o nosso número principal.
O teste deu mais (0.86), mas são 142 crianças: um Present vale quase 2 pontos e o intervalo é ±0.07. E calhou ter menos Unknown (9 contra 13), a classe mais difícil. Não é um modelo melhor, é uma amostra mais fácil. A faixa cinzenta são as melhores equipas da PhysioNet 2022 nos mesmos dados públicos: estamos perto.
Comparação: CNN e RNN empatam dentro do ruído. O limite são os dados, não a arquitetura.
TELMA (10 s): limitação comum, o Unknown: não é um som, é uma etiqueta de qualidade da gravação. E crianças com menos válvulas têm nota mais baixa.
YUNNIE (10 s): trabalho futuro: um detetor de qualidade que pede nova gravação em vez de adivinhar, e usar a segmentação S1/S2.
NOA: "Obrigada, ficamos para perguntas." O slide fica aqui durante as perguntas.
