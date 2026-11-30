# Falas para a apresentação: o que sabemos dizer sobre os nossos números

Pontos que mostram que percebemos os resultados, com os termos técnicos.
A explicação detalhada e as fontes estão no README (secções "How to read these numbers" e "Limitations").

## Os números

| Modelo | Validação (split fixo) | Validação cruzada, 5 folds (honesta) | Teste (n=142) |
|---|---|---|---|
| CNN (CRNN) | 0.824 | ~0.773 | 0.859 (IC 95% 0.78–0.92) |
| RNN (LSTM bidirecional) | — | 0.782 | 0.837 (IC 95% 0.75–0.91) |

A métrica é a weighted accuracy da PhysioNet 2022, com pesos Present 5, Unknown 3 e Absent 1.

## 1. A validação (0.824) tem viés otimista

- **Termo técnico:** viés otimista, também chamado viés de seleção (*optimistic / selection bias*).
- **Causa:** os limiares de decisão (t_present, t_unknown) e a época do early stopping foram escolhidos no mesmo conjunto de validação onde medimos a nota. Escolher a melhor de várias tentativas num conjunto pequeno inclui sorte.
- **Analogia:** é como fazer o mesmo simulado 30 vezes e reportar a melhor nota.
- **É escolha ou acontece?** A escolha foi nossa: usar a validação para afinar e para reportar, o que é prática comum com poucos dados. Feita a escolha, o viés aparece sozinho.
- **Como medimos o viés:** usámos validação cruzada por sujeito nos 800 pacientes de treino+validação. Os limiares foram escolhidos em 4 folds e aplicados ao 5.º, que nunca foi usado para escolher nada. Resultado: ~0.77, ou seja, o viés vale ~5 pontos.
- **Frase:** "O WA de validação (0.824) tem viés otimista, porque os limiares e o early stopping foram escolhidos nesse conjunto. A estimativa sem viés, por validação cruzada, é ~0.77."

## 2. O teste (0.859) tem alta variância amostral

- **Termo técnico:** variância amostral; efeito da composição das classes.
- **Teste pequeno:** são 142 pacientes. Um paciente Present vale 5 pontos, e 2 Present a mais ou a menos mudam a nota em ~4 pontos (0.859 para 0.822).
- **Menos casos da classe difícil:** o teste tem menos casos Unknown (9, 6.3%) do que a validação (13, 8.9%). Unknown é a classe mais difícil (o modelo acerta ~2 em 9), por isso, com menos casos dela, a nota sobe sem o modelo ser melhor. Isto explica a maior parte da diferença entre validação e teste.
- **Present quase perfeito:** acertámos 28 de 29 Present no teste (96.6%), acima do habitual.
- **Intervalo de confiança:** reportamos o IC 95% por bootstrap de sujeitos (as duas IDs da mesma criança são reamostradas juntas): 0.78–0.92.
- **"Sortudo" não quer dizer falso:** o teste foi usado só no fim e não decidiu nada. É uma medição única e ruidosa. A estimativa estável é a da validação cruzada.
- **Frase:** "O teste tem alta variância amostral: 2 pacientes Present valem ~4 pontos e calhou ter menos casos Unknown, a classe mais difícil. Por isso reportamos o IC por bootstrap e usamos a validação cruzada como estimativa principal."

## 3. Verificámos que não há vazamento de dados (*data leakage*)

- **Split por sujeito:** 70 crianças têm duas IDs de paciente ("Additional ID"). Agrupámos essas IDs para que a mesma criança nunca apareça em dois conjuntos. Um split antigo tinha 76 IDs nesta situação, e foi corrigido.
- **Sem duplicados:** não há áudios repetidos entre treino e teste.
- **Normalização:** usa só estatísticas do conjunto de treino.
- **Métrica:** é idêntica ao código oficial da PhysioNet 2022.
- **Metadados:** modelos que usam só metadados (idade, sexo, etc.) não passam do nível trivial, por isso o modelo não está a usar atalhos.
- **Reprodutibilidade:** num clone limpo, reproduzimos o 0.859 exatamente (as probabilidades coincidem até ~3e-6).

## 4. O teste não decidiu nada

- Todas as escolhas foram feitas em treino/validação ou em validação cruzada: arquitetura, variantes, limiares e regra de agregação.
- O teste foi lido uma vez por modelo final.
- **Termo técnico:** evitar *test set leakage* / *overfitting to the test set*.

## 5. CNN e RNN empatam

- Validação cruzada: CNN ~0.773 e RNN 0.782. A diferença está dentro do ruído entre seeds (±0.01).
- As variantes testadas (outros otimizadores, MFCC, LSTM/GRU, pooling, etc.) também ficaram dentro desse ruído. O desempenho está limitado pelos dados, não pela arquitetura.
- **Ponto fraco:** a RNN nunca prevê Unknown. Unknown é a classe mais difícil para os dois modelos.

## 6. Comparação com a literatura

- As melhores equipas da PhysioNet 2022, avaliadas em validação cruzada nos dados públicos, ficaram entre 0.79 e 0.83. O nosso ~0.77–0.78 está perto disso.
- O 0.780 do topo no teste escondido da competição não é diretamente comparável, porque os dados são diferentes.
