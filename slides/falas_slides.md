# Falas por slide (geradas de slides/scripts/build_deck.py)

Números finais: results/hparam/ (cópia em slides/data/hparam/).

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

## 4. Any valve flags the child; test read once

NOA (60 s). Como passamos de janelas para uma previsão por criança, e como medimos.
Primeiro, a probabilidade de uma gravação é a média das suas janelas de 4 s. Depois, uma regra hierárquica sobre as válvulas: se alguma tem P(Present) acima de t_P, a criança é Present; senão, se alguma tem P(Unknown) acima de t_U, é Unknown; senão é Absent.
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

## 7. Tuning fooled validation; CV did not

TELMA (60 s). Para o modelo final fizemos uma busca de hiperparâmetros: 17 configurações na validação (WA de 0.746 a 0.856), e as 3 melhores repetidas com 3 seeds. Todas usam SpecAugment forte e ganharam até +0.03 na validação.
Mas a validação são só 146 crianças, e escolher entre 17 configurações nessas crianças é ajustar-se a elas. Por isso passámos as candidatas pela validação cruzada de 5 folds: a original fica em 0.773, a c08 em 0.769, a c11 cai para 0.731. O ganho era viés de seleção. Escolhemos pela CV, e ganhou o modelo original.
Resultado: ensemble das 3 CRNN (validação 0.824), teste lido uma vez: WA 0.859, IC 95% por bootstrap de crianças 0.78–0.92.
Matriz (linhas = previsão, colunas = verdade): 28 de 29 Present encontrados. Os erros vão para o Present (7 Absent previstos como Present): de propósito, a métrica pesa um sopro falhado 5 vezes mais. Ponto fraco: Unknown, 2 de 9.
Agora a Yunnie com a RNN.

## 8. Gates matter; the rest moved little

YUNNIE (80 s). Na RNN, a mesma janela log-mel é lida como uma sequência: 400 passos de 10 ms, cada passo um vetor de 64 bandas. Mudámos uma coisa de cada vez, com o mesmo protocolo da CNN (3 seeds, SpecAugment, gradient clipping).
Primeiro a célula. A RNN simples fica em 0.577, perto de dizer sempre Present (linha tracejada, 0.49). GRU e LSTM chegam a 0.78: cerca de +0.20, muito acima da variação entre seeds. Com 200 passos (frames juntos 2 a 2) dá o mesmo.
Diagnóstico: a loss de treino da RNN simples fica em 1.04, perto de ln 3 = 1.10, a loss de adivinhar. Mas ela decora 200 janelas, por isso o código está certo: o gradiente atravessa a mesma camada 400 vezes e desaparece (vanishing gradient). As portas da GRU e da LSTM guardam informação e gradiente.
Depois afinámos a GRU: bidirecional e duas camadas 0.790, dentro de um desvio padrão; média dos estados pior (0.761).
O que mais ajudou foi pôr convoluções à frente (0.809), igual ao CRNN da Telma (0.808). Mas aí é a mesma família da CNN, por isso o modelo final da parte RNN é só recorrente.

## 9. Search helped; adult pre-training did not

YUNNIE (60 s). Para o modelo final da RNN fizemos uma busca aleatória na validação: tipo de célula, tamanho, camadas, direção, número de passos, learning rate, SpecAugment. 16 configurações (WA de 0.658 a 0.827); as 3 melhores repetidas com 3 seeds.
Ganhou a c09: GRU bidirecional, 2 camadas de 128, 200 passos (frames juntos 2 a 2), SpecAugment forte: 0.816 ± 0.010, contra 0.790 da configuração fixa do primeiro protocolo.
Transfer learning: pré-treinámos a c09 na PhysioNet/CinC 2016 (3240 gravações, normal/anormal, sobretudo adultos) e afinámos no CirCor: 0.808, abaixo do treino do zero. A regra, fixada antes, era só ficar se ganhasse; não ficou. Gravações de adultos com outros estetoscópios não ajudam a ouvir sopros de crianças.
Teste, lido uma vez: WA 0.844, IC 95% 0.77–0.91. Encontra os mesmos 28 de 29 Present e mais Unknown (3 de 9), mas com mais falsos alarmes: 16 Absent previstos como Present.
Limitação: não houve tempo para validação cruzada desta RNN (treina em CPU), por isso o ganho na validação não está verificado como o da CNN.

## 10. A tie within noise, and validation flatters

NOA (45 s). Como ler os números. A validação (círculos vazios) é otimista: limiares, época e, agora, hiperparâmetros foram escolhidos nesses 146 pacientes. Na CNN medimos esse viés com validação cruzada de 5 folds por criança: 0.824 na validação, 0.773 na CV. É o número honesto. A RNN não tem CV, por isso o 0.820 dela também deve estar inflacionado.
O teste deu 0.859 e 0.844, mas são 142 crianças: um Present vale quase 2 pontos e os intervalos sobrepõem-se quase todo. E o teste calhou ter menos Unknown (9 contra 13), a classe mais difícil. A faixa cinzenta são as melhores equipas da PhysioNet 2022 nos mesmos dados públicos: estamos perto.
Comparação: as duas famílias empatam. Ambas encontram 28 de 29 Present; a RNN tem mais falsos alarmes, a CNN menos Unknown.
TELMA (10 s): limitação comum, o Unknown: não é um som, é uma etiqueta de qualidade da gravação. E crianças com menos válvulas têm nota mais baixa (0.76 contra 0.90).
YUNNIE (10 s): trabalho futuro: validação cruzada da RNN, um detetor de qualidade que pede nova gravação, e usar a segmentação S1/S2.
NOA: "Obrigada, ficamos para perguntas." O slide fica aqui durante as perguntas.
