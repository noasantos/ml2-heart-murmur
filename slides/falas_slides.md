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

## 4. A murmur may be audible at one valve only, so any valve can flag the child

NOA (35 s). Como passamos de janelas para uma previsão por criança.
Primeiro, a probabilidade de uma gravação é a média das suas janelas de 4 s.
Depois, uma regra hierárquica sobre as válvulas: se alguma válvula tem P(Present) acima de t_P, a criança é Present; senão, se alguma tem P(Unknown) acima de t_U, é Unknown; senão é Absent.
Porquê o máximo e não a média: o sopro pode ouvir-se só numa válvula. Este exemplo é real (previsões fora do fold): três válvulas parecem normais, só a tricúspide dispara com 0.79, e a regra apanha o sopro. Com a média, perdíamos esta criança.
Os limiares são escolhidos na validação, nunca no teste. Testámos outras regras (média, top-2) em validação cruzada: top-2 deu +0.01, dentro do ruído, por isso não mudámos.

## 5. The test set decided nothing

NOA (40 s). O protocolo. Dividimos por criança, não por gravação, estratificado pela etiqueta: 654 treino, 146 validação, 142 teste.
Detalhe que encontrámos na auditoria: 70 crianças foram a duas campanhas e têm dois IDs (coluna Additional ID). Agrupámo-las, para a mesma criança nunca estar em treino e teste. Um split antigo tinha 76 IDs nessa situação; foi corrigido.
Todas as decisões (arquitetura, época do early stopping, limiares, ensemble) foram tomadas em validação ou em validação cruzada de 5 folds nos 800 de treino+validação. O teste foi lido uma vez por modelo final.
Verificámos também: normalização só com o treino, métrica igual ao código oficial, e modelos só com metadados (idade, sexo, número de gravações) não passam do trivial. Num clone limpo reproduzimos o resultado do teste exatamente.
Agora a Telma apresenta a CNN.

## 6. Each idea was kept only if it beat the spread between seeds

TELMA (60 s). Cada linha é uma experiência, cada ponto uma seed. Só mantivemos uma ideia se a melhoria fosse maior do que a variação entre seeds.
Começámos com uma CNN 2D simples (4 blocos, 98 mil parâmetros): 0.749.
SpecAugment: durante o treino escondemos faixas de frequência e de tempo; o modelo não pode depender de um detalhe. Subiu pouco (0.759) mas reduziu a variação.
ResNet18 pré-treinada no ImageNet: 0.797. As features aprendidas em fotos (bordas, texturas) transferem para espectrogramas.
O que não ajudou: learning rate mais baixo e congelar camadas. Congelar 2 grupos teve uma seed boa, mas uma variação enorme (±0.027).
A seguir mudámos a ideia: o som é uma sequência, não uma foto. Uma CNN 1D com filtros só ao longo do tempo, vendo todas as bandas de uma vez: 0.782, com variação mínima e 6 vezes mais rápida do que a ResNet18.
Juntando uma GRU bidirecional por cima, o CRNN: 0.808, a melhor média.

## 7. Sound is a sequence, not a photo: the CRNN beats the pretrained ResNet with 51× fewer weights

TELMA (50 s). O modelo final da CNN, o CRNN.
A entrada é a janela log-mel, 64 bandas por 400 frames. Três blocos Conv1d: o filtro tem 5 frames (50 ms) e cobre todas as bandas; cada bloco tem BatchNorm, ReLU e max-pooling que divide o tempo por 2. No fim temos 50 passos de 80 ms com 128 features.
A CNN encontra padrões curtos; a GRU bidirecional lê esses padrões por ordem, nos dois sentidos, e por isso sabe onde está o som entre dois batimentos.
Comparação em baixo: o CRNN tem 219 mil parâmetros, 51 vezes menos do que a ResNet18 (11.2 milhões), não precisa de pré-treino, treina em 9 s por época contra 53 s, e tem a melhor média de validação.
Treino: cross-entropy com pesos inversos à frequência das classes, Adam lr 1e-3, weight decay 1e-4, batch 64, gradient clipping 1, early stopping com paciência 6 no WA de validação por paciente.

## 8. Three CRNNs averaged: errors lean towards Present, on purpose

TELMA (50 s). Comparámos 5 ensembles na validação, definidos antes de ver os resultados. Cada seed erra de forma diferente, por isso a média das 3 CRNN é melhor do que qualquer uma sozinha: 0.824. Misturar arquiteturas (CRNN + ResNet18 + 1D CNN) não ajudou.
No teste, lido uma vez: WA 0.859, intervalo de confiança 95% por bootstrap de crianças 0.78–0.92.
Leitura da matriz (linhas = previsão, colunas = verdade): encontramos 28 de 29 Present. Os erros vão para o lado do Present (7 Absent previstos como Present): é de propósito, porque a métrica pesa um sopro falhado 5 vezes mais. Os limiares escolhidos na validação trocam falsos alarmes por quase nenhum sopro perdido.
O ponto fraco: Unknown, só 2 de 9. Unknown não é um som, é uma etiqueta de qualidade da gravação; essas crianças soam a Present ou a Absent.
Agora a Yunnie com a RNN.

## 9. Without gates the network forgets: a simple RNN stays near chance

YUNNIE (60 s). Na RNN, a mesma janela log-mel é lida como uma sequência: 400 passos de 10 ms, cada passo um vetor de 64 bandas (ou 200 passos, juntando frames 2 a 2).
Primeira pergunta: que célula recorrente? Mudámos só a célula, com o mesmo protocolo da CNN (3 seeds, SpecAugment, clipping).
A RNN simples fica em 0.58–0.60, quase igual a dizer sempre Present (0.49). GRU e LSTM chegam a 0.77–0.78: +0.19, muito acima da variação entre seeds.
Diagnóstico: a loss de treino da RNN simples fica em 1.04, perto de ln 3 = 1.10, que é a loss de adivinhar ao acaso. Mas consegue decorar 200 janelas (loss 0.0007), por isso o código está certo; o problema é de otimização: o gradiente tem de atravessar a mesma camada centenas de vezes e desaparece (vanishing gradient). As portas da GRU e da LSTM guardam a informação e o gradiente ao longo da sequência.
GRU contra LSTM, 400 contra 200 passos: diferenças dentro de um desvio padrão.

## 10. Reading the window in both directions was the one change that helped

YUNNIE (50 s). Partimos da melhor da fase 1, GRU com 400 passos, e mudámos uma coisa de cada vez.
Bidirecional: 0.811 ± 0.009, +0.028 com pouca variação. Ler a janela nos dois sentidos deixa cada passo usar o que vem depois: o sopro está entre S1 e S2, e saber onde fica o S2 seguinte ajuda.
Duas camadas empilhadas (dropout 0.3): igual (0.782). Média de todos os estados escondidos em vez do último: um pouco pior (0.769).
A GRU bidirecional trabalha diretamente sobre os frames log-mel, com 50 mil parâmetros, e iguala na validação o CRNN da Telma (0.808), que tem 4 vezes mais.
Também testámos trocar a GRU do CRNN por uma LSTM: não ajudou (0.798).

## 11. The final RNN on the same 142 test children

YUNNIE (40 s). O modelo recorrente final: 3 GRU bidirecionais (seeds 42, 1, 2) com as probabilidades das gravações em média, e limiares escolhidos na validação. Decisão do grupo: o modelo final da parte RNN é só recorrente (sem a parte convolucional), para comparar duas famílias distintas.
No teste: [ler o WA e o intervalo]. Encontra [x] de 29 Present. Como na CNN, a classe Unknown é a mais difícil.
NOTA: números marcados provisional até a reprodução terminar.

## 12. Validation flatters, the test is noisy: CV is the honest number

NOA (60 s). Como ler estes números; é a parte onde mostramos que percebemos os resultados.
A validação (círculos vazios) tem viés otimista ou de seleção: os limiares e a época foram escolhidos nesses 146 pacientes. É como fazer o mesmo simulado muitas vezes e reportar a melhor nota.
Para medir esse viés usámos validação cruzada de 5 folds por criança: limiares escolhidos em 4 folds e aplicados ao 5.º, que nunca escolheu nada. Dá ~0.77–0.78: o viés vale cerca de 5 pontos. Este é o nosso número principal.
O teste deu mais alto (0.86) mas tem alta variância amostral: 142 crianças, um Present vale quase 2 pontos, e o intervalo de confiança é ±0.07. E calhou ter menos Unknown (9 contra 13), a classe mais difícil: aplicando os recalls da validação à composição do teste dá 0.855. Ou seja, não é um modelo melhor, é uma amostra mais fácil.
A faixa cinzenta: as melhores equipas da PhysioNet 2022 em validação cruzada nos mesmos dados públicos ficaram entre 0.79 e 0.83. Estamos perto. O 0.78 do teste escondido da competição não é comparável.
Conclusão: CNN e RNN empatam dentro do ruído.

## 13. What we take away

TODOS (40 s, uma frase cada).
TELMA: as duas famílias empatam; todas as variantes ficaram dentro da variação entre seeds. O limite são os dados.
YUNNIE: o ponto fraco comum é o Unknown. Não é um som, é uma etiqueta de qualidade da gravação; trabalho futuro: um detetor de qualidade que pede nova gravação em vez de adivinhar.
NOA: crianças com menos gravações têm nota mais baixa (0.76 contra 0.90). Num conjunto escondido com menos válvulas por criança esperamos uma nota mais baixa.

## 14. Thank you.

Perguntas. Prováveis: porquê o máximo sobre as válvulas; porquê o teste é mais alto do que a validação; porque a RNN simples falha; o que fariam com mais tempo. Os slides de apêndice têm as tabelas completas.

## 15. Leakage and shortcut checks

Apêndice: verificações de vazamento de dados e atalhos.

## 16. Every cross-validated variant, out-of-fold

Apêndice: todas as variantes em validação cruzada (5 folds por criança, 1 seed salvo indicado). Diferenças de 0.01–0.015 estão dentro da variação entre seeds (0.010 na LSTM). Verde = família CNN, roxo = RNN. 100 passos = frames médios 4 a 4 (40 ms).

## 17. Training settings, side by side

Apêndice: hiperparâmetros. A RNN usa o mesmo ciclo de treino da CNN (src/train.py), para a comparação ser justa.

## 18. Published results on the same task and metric

Apêndice: comparação com a literatura. Os números comparáveis são os de validação cruzada nos dados públicos.

## 19. Single models on the test set do not follow validation

Apêndice: cada modelo individual no teste, só como referência. A ordem no teste não segue a da validação: com 142 crianças, o teste é uma medição ruidosa.
