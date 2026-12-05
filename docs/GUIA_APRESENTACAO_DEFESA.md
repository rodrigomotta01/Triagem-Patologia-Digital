# Guia de Apresentação — Defesa Individual (08/12/2026)

**Grupo:** Rodrigo Motta · Giovane Santos de Lima Bahia · Yago Amaral Souza

Este guia foi pensado para apresentar o projeto **PathoShift-CRC** com tranquilidade, domínio técnico e naturalidade — sem precisar decorar texto, sabendo exatamente **o que mostrar**, **o que falar em cada minuto** e **como responder às perguntas mais prováveis do professor**.

---

## 1. Cola Rápida (Números que Vale Ter na Ponta da Língua)

| Item | Valor oficial |
| :--- | :--- |
| **Dataset** | `PathoShift-CRC` (subconjunto `NCT-CRC-HE-100K-NONORM`, **9 classes**, `224×224` TIFF): **9.000 treino**, **2.250 validação**, **2.250 robustez** (4 perturbações determinísticas). |
| **Classificador fixo** | `HSV (96) + LBP (26) + RGB/Entropia (7) = 129 dims` $\to$ `StandardScaler + SVM RBF (C=1.0, seed=42)`. |
| **Proposta (`E4`)** | **Filtro Bilateral leve** (`d=5, σ_cor=35, σ_esp=35`) $\to$ **Reinhard `tissue-aware`** (mediana de 200 tiles de treino filtrando fundo só por pixels `>=85%`, proteção de fundo branco e *clamping* `[0.5, 2.0]`). |
| **Baseline puro (`E0`)** | Val F1 = **0,9353** $\to$ Rob F1 = **0,5648** ($\Delta\text{F1} = +0{,}3705$, queda de 39,6%). |
| **Reinhard Etapa 1 (`E1`)** | Val F1 = **0,9188** $\to$ Rob F1 = **0,6636** ($\Delta\text{F1} = +0{,}2552$). |
| **Ablação A (`E2`, só Reinhard)** | Val F1 = **0,9139** $\to$ Rob F1 = **0,6926** ($\Delta\text{F1} = +0{,}2213$). |
| **Ablação B (`E3`, só Bilateral)** | Val F1 = **0,9347** $\to$ Rob F1 = **0,6727** ($\Delta\text{F1} = +0{,}2620$). |
| **Proposta (`E4`, A + B)** | Val F1 = **0,9259** $\to$ Rob F1 = **0,8123** ($\Delta\text{F1} = +0{,}1136$ — **queda reduzida em 69,3%**, **+24,75 pp** sobre `E0`). |
| **Saldo qualitativo (`E4` vs `E0`)** | **622 casos recuperados** vs. 49 regressões (**+573 acertos líquidos**); ganho em **todas as 9 classes** (+11 a +31 pp). |
| **Custo CPU-only (sem GPU)** | Inferência: **139,1 s** (val) e **142,5 s** (rob) — **4× abaixo de 600 s**; modelo de **1,62 MiB** (`< 500 MiB`). |

---

## 2. Roteiro da Apresentação (Estrutura para 6 a 8 Minutos)

*(Se o professor der apenas 3–4 minutos, concentre-se nos Blocos 1, 3, 4 e 5!)*

### Bloco 1 — Contexto e Pergunta de Investigação (~1 min)
- **Mostrar na tela:** Página 1 do PDF (`relatorio_pathoshift_crc.pdf`) e `eda_classes_mosaic.png`.
- **O que falar:**
  - *"Eu aproveitei a base do meu pipeline clássico da Etapa 1 (`Triagem-Patologia-Digital`) e migrei para o `PathoShift-CRC` com 9 classes e 11.250 tiles 224×224."*
  - *"Em vez de trocar o modelo por uma rede pesada, eu quis responder uma pergunta clara de Processamento de Imagens: mantendo o classificador clássico totalmente fixo (`HSV + LBP + Estatísticas + SVM RBF`), será que combinar filtragem bilateral leve com uma normalização Reinhard `tissue-aware` consegue reduzir de verdade a queda de F1-macro ($\Delta\text{F1}$) sob as 4 perturbações de robustez?"*

### Bloco 2 — O que descobri na EDA e na Auditoria da Etapa 1 (~1,5 min)
- **Mostrar na tela:** `eda_quality_by_class.png` e **`pdi_before_after_comparison.png`** *(essa figura impressiona muito!)*.
- **O que falar:**
  - *"Primeiro fiz a EDA olhando **só o `train.csv`**. Ela mostrou que `BACK` tem 97% de pixels brancos e `ADI` tem 85%, enquanto os outros 7 tecidos ficam abaixo de 22%."*
  - *"Na auditoria do código da Etapa 1, achei bugs sérios que corrigi antes de rodar qualquer experimento: (1) o `evaluation_results.json` antigo tinha vazamento porque avaliava o dataset inteiro; (2) o histograma de Hue fatiava até 256 em vez de 180, desperdiçando 30% dos bins; e (3) o pior deles — dá para ver nessa figura (`pdi_before_after_comparison.png`): como o `train.csv` é ordenado alfabeticamente, `images[0]` era um tile de gordura (`ADI`), quase todo branco! O Reinhard antigo lavava tumor e linfócitos e explodia ruído colorido em cima do vidro branco (`BACK`)."*
  - *"Para resolver isso, criei o Reinhard `tissue-aware`: ele calcula a mediana em CIELAB de 200 tiles válidos do treino (filtrando fundo só pelos pixels `>=85%`, nunca pelo rótulo), preserva tiles de fundo intactos e aplica clamping de ganho `[0.5, 2.0]`. Antes dele, aplico um filtro bilateral leve para limpar ruído e blocos JPEG sem borrar os núcleos celulares."*

### Bloco 3 — Rigor Anti-Vazamento e Leitura 100% Cega (~1 min)
- **Mostrar na tela:** Seção 4.3 do PDF (ou `tests/test_pipeline.py` / `outputs/freeze_record.json`).
- **O que falar:**
  - *"Eu blindei o pipeline contra vazamento por construção: o treino recusa qualquer arquivo que não seja `train.csv`; a inferência descarta a coluna `label` na entrada e todas as funções recebem apenas o array `np.ndarray` de pixels — nunca o nome da pasta ou o `image_id`."*
  - *"Para provar isso, criei o teste `test_blind_inference_invariance`: ele copia imagens para uma pasta anônima (`anon_0000.tif`), tira a coluna `label`, embaralha as linhas e verifica que as predições são bit a bit idênticas."*
  - *"Além disso, rodei a ablação só na validação e gravei `outputs/freeze_record.json` com os hashes SHA-256 de todos os YAMLs e modelos no commit `fdd68f8` **antes** de ler `robustness.csv`. Depois que abri a robustez, não mudei um único parâmetro."*

### Bloco 4 — Resultados da Ablação e Sinergia (~1,5 min)
- **Mostrar na tela:** Tabela 1 + `ablation_val_vs_robustness.png` + **`robustness_by_perturbation.png`**.
- **O que falar:**
  - *"Aqui está o resultado mais legal do trabalho, todo calculado pelo avaliador oficial `evaluate_pathoshift_crc.mjs`:"*
  - *"O baseline cru (`E0`) até vai bem na validação limpa (0,9353), mas desaba para **0,5648** na robustez — uma queda de 0,37 pontos."*
  - *"Quando isolamos cada etapa na ablação, fica claro por que nenhuma sozinha basta: só o Reinhard (`E2`) melhora brilho/contraste (sobe para 0,60), mas sofre no ruído (0,53). Só o Bilateral (`E3`) salva o ruído (0,79) e o desfoque (0,79), mas colapsa em brilho/contraste (0,13)."*
  - *"Quando combinamos os dois na nossa proposta `E4`, acontece uma **sinergia super-aditiva**: ela vence ambos em **todas as 4 perturbações** (`0,68 / 0,84 / 0,80 / 0,91`), chegando a **0,8123** de F1-macro (+24,75 pp sobre o baseline) e cortando a queda $\Delta\text{F1}$ em **69,3%** (de 0,3705 para 0,1136)."*
  - *"Também testei CLAHE (`E5`) e features de qualidade (`E4q`): `E4` continuou sendo o melhor conjunto geral e 44% mais rápido que CLAHE, rodando tudo em CPU em apenas **142 segundos** com modelo de **1,62 MiB**."*

### Bloco 5 — Análise de Erros, Limitações e Conclusão (~1,5 min)
- **Mostrar na tela:** `cm_robustness_proposal.png`, `robustness_visual_comparison.png` e `gallery_success_and_errors_robustness.png`.
- **O que falar:**
  - *"Qualitativamente, `E4` recuperou **622 casos** que o baseline errava (e regrediu só em 49), melhorando todas as 9 classes — dá para ver exemplos reais recuperados nas 4 perturbações (`TUM`, `MUS`, `LYM`, `DEB`)."*
  - *"Olhando com honestidade para a matriz de confusão onde ainda erramos: o maior erro residual é **`ADI` confundido com `BACK` (43%)**. O motivo é físico e bem claro: gordura já é 85% branca; quando aplicamos brilho +15% e contraste 1,2×, as membranas fininhas estouram perto de 255, o tile passa do limiar de 85% e parece vidro vazio. Também há confusões histológicas clássicas entre `TUM`/`NORM` (15%) sob desfoque e `MUS`/`STR` (11%) sob JPEG."*
  - *"Por fim, reconheço explicitamente que o dataset não tem ID de paciente — a divisão é por tile —, que perturbações sintéticas não esgotam mudanças reais entre hospitais e que este é um protótipo acadêmico, não um sistema clínico."*

---

## 3. Banco de 12 Perguntas Difíceis do Professor (com Respostas Prontas)

### 1. *"Por que você não usou uma CNN pré-treinada (ResNet/ConvNeXt)?"*
> *"O enunciado permitia redes neurais, mas não exigia, e valorizava a qualidade e justificativa do processamento de imagens e comparação justa com o baseline. Usar o SVM clássico fixo permitiu isolar 100% o efeito causal do PDI (sem depender de pesos pré-treinados no ImageNet), garantindo transparência matemática total na defesa, inferência em 2,3 minutos em CPU-only e modelo de apenas 1,62 MiB."*

### 2. *"Como eu sei que você não ficou testando parâmetros em `robustness.csv` até melhorar a nota?"*
> *"Três provas auditáveis: (1) todos os hiperparâmetros do SVM (`C=1.0`, `gamma='scale'`), os parâmetros do bilateral (`d=5, 35, 35`) e a proposta `E4` foram fixados a priori antes da execução; (2) o comando `compare-val` roda exclusivamente em `validation.csv` e gera `outputs/freeze_record.json` com os hashes SHA-256 de cada YAML e de cada `.joblib`, registrado no commit `fdd68f8` do Git antes de abrir `robustness.csv`; e (3) o comando `evaluate-final` verifica todos os 14 hashes e recusa rodar se qualquer arquivo tiver sido alterado. Inclusive, mantivemos a fraqueza residual em `ADI` sem voltar atrás para tunar o limiar de 85%."*

### 3. *"O `image_id` e a pasta contêm o nome da classe (`ADI/ADI-*.tif`). Como garantir que o modelo não usou isso?"*
> *"Por construção de código e por teste automatizado. Na leitura (`load_inference_manifest`), a coluna `label` é descartada e o objeto `InferenceRecord` nem tem atributo de rótulo. Todas as funções de pré-processamento, extração e predição aceitam exclusivamente o array `np.ndarray` de pixels. E o teste `test_blind_inference_invariance` em `tests/test_pipeline.py` copia as imagens para uma pasta plana `anon_0000.tif` sem subpastas, remove a coluna `label`, troca os IDs e embaralha a ordem — exigindo predições bit a bit idênticas."*

### 4. *"Por que o baseline cru (`E0`) teve F1 ligeiramente maior que `E4` na validação limpa (0,9353 vs 0,9259)?"*
> *"Porque na validação limpa não há mudança de domínio: `train.csv` e `validation.csv` vêm do mesmo conjunto `NCT-CRC-HE-100K-NONORM`, então pequenas diferenças naturais de brilho/intensidade entre classes ajudam o SVM in-domain. Ao normalizar cor e suavizar com bilateral, abrimos mão de apenas 0,94 ponto percentual no cenário ideal limpo em troca de ganhar +24,75 pontos percentuais sob perturbação. É o trade-off clássico de invariância vs. especificidade."*

### 5. *"Por que o Reinhard da Etapa 1 (`E1`) foi pior que `E2` e até piorou o JPEG em relação a `E0`?"*
> *"Por dois motivos que comprovamos visualmente na Figura 3: primeiro, ele ajustava a referência em `images[0]`, que em ordem alfabética é uma imagem `ADI` (quase branca), desbotando tecidos densos; segundo, ele não tinha clamping de ganho nem proteção de fundo, então em regiões quase uniformes ou com blocos JPEG (`sigma_src` muito pequeno), o fator `sigma_target / sigma_src` amplificava os artefatos de bloco."*

### 6. *"Por que o filtro bilateral vem ANTES do Reinhard e não depois?"*
> *"Porque o Reinhard usa a média e o desvio padrão ($\sigma_{\text{src}}$) da imagem para calcular o fator de escala. Se a imagem tiver ruído gaussiano forte (`stddev=12`) ou blocos JPEG, o ruído infla $\sigma_{\text{src}}$ e distorce a transferência cromática. Limpar primeiro com o bilateral preserva as bordas celulares e entrega um sinal mais limpo para estimar as estatísticas CIELAB."*

### 7. *"Por que `ADI` caiu tanto na robustez (F1 de 0,97 para 0,68; 43% previsto como `BACK`)?"*
> *"Porque `ADI` já nasce muito perto do nosso limiar fixo de fundo (média de 84,9% de pixels brancos na EDA). Sob `brightness_contrast` (`+0,15` brilho e `1,20×` contraste), as paredes celulares rosadas muito finas clareiam acima de 220 e o tile cruza os 85%, sendo preservado sem normalização e confundido com `BACK`. Não alteramos o limiar para não violar o congelamento; como trabalho futuro, combinar `white_ratio` com gradiente/saturação (ainda só por pixels) resolve esse caso."*

### 8. *"O enunciado só dá `brightness=0.15;contrast=1.20` sem a fórmula exata. Como você implementou?"*
> *"Adotamos fórmulas determinísticas padrão e documentamos isso explicitamente no código (`perturbations.py`) e na Seção 4.3 do relatório: brilho/contraste como $\text{clip}(c\cdot(I-127{,}5)+127{,}5+b\cdot 255,\,0,\,255)$, JPEG com Pillow em RGB (`quality=35`), blur gaussiano isotrópico ($\sigma=1{,}2$) e ruído aditivo $\mathcal{N}(0, 12^2)$ com `np.random.default_rng(seed)`. Além disso, os campos de perturbação são descartados imediatamente após gerar os pixels — o modelo nunca vê qual perturbação ocorreu."*

### 9. *"No SVM com `probability=True`, `predict()` e `argmax(predict_proba)` podem divergir. Você percebeu isso?"*
> *"Sim! Por causa da calibração de Platt interna do `SVC`, `predict()` pode escolher uma classe diferente da maior probabilidade. Como o contrato oficial exige que `confidence` seja a probabilidade da classe predita, em `SVMBaseline.predict_with_confidence()` sempre derivamos `predicted_label = classes_[argmax(proba)]` e `confidence = clip(max(proba), 0, 1)`, validado em teste unitário."*

### 10. *"Esses 92,6% na validação e 81,2% na robustez significam que o modelo pode ser usado em clínica?"*
> *"De forma alguma. Primeiro porque o dataset público não fornece ID de paciente, então tiles de uma mesma lâmina podem aparecer no treino e na validação (validação por tile não é validação clínica). Segundo porque tiles isolados de 224×224 não têm o contexto macroscópico da lâmina inteira (WSI) e ainda temos 135 erros com confiança acima de 80% na robustez. O projeto é estritamente acadêmico."*

### 11. *"Como você usou IA nesse trabalho?"*
> *"Usei assistência de IA como apoio de engenharia: para auditar sistematicamente o código antigo da Etapa 1, estruturar os testes de cegueira e o bloqueio de congelamento SHA-256, organizar visualizações e revisar o texto do relatório. Nenhuma imagem foi enviada para serviços externos, e 100% dos treinos, testes e métricas foram executados localmente em CPU e verificados pelo avaliador oficial `evaluate_pathoshift_crc.mjs`."*

### 12. *"Quanto tempo demora e quanto pesa para eu reproduzir no meu PC?"*
> *"O `.zip` inteiro tem 43,8 MiB (sem nenhuma imagem do dataset). O bundle congelado `models/e4_proposal_full.joblib` tem só 1,62 MiB e a inferência completa roda em ~2,3 minutos por manifesto em CPU-only (sem GPU), usando menos de 400 MB de RAM em streaming."*

---

## 4. Comandos Curtos para Mostrar ao Vivo na Defesa (via `run.py`)

Não precisa decorar comandos gigantes! Criamos o atalho **`run.py`** na raiz do projeto com comandos de **3 palavras** para rodar ao vivo:

| Comando curto | Tempo | O que mostra na hora para o professor |
| :--- | :---: | :--- |
| `python run.py resultados` | ~0,5 s | Imprime a tabela completa (`E0`–`E5`), $\Delta\text{F1}$, as 4 perturbações e os 622 casos recuperados. |
| `python run.py avaliar` | ~1 s | Executa o **avaliador oficial do professor (`evaluate_pathoshift_crc.mjs`)** ao vivo nos dois CSVs e mostra Accuracy, F1-macro, $\Delta\text{F1}$ e F1 das 9 classes. |
| `python run.py testar` | ~15 s | Roda os **10 testes ao vivo**, provando na tela o bloqueio anti-vazamento, a **leitura 100% cega em pasta anônima** e o bloqueio de adulteração do congelamento. |
| `python run.py checar` | ~1 s | Audita os manifestos do pacote oficial em modo somente leitura (0 sobreposição entre treino/val/robustez). |
| `python run.py prever` | ~4,5 min | *(Só se o professor pedir para rodar inferência do zero)* Gera os 2 CSVs cegamente em CPU e já chama o avaliador oficial. |

**Ordem recomendada se o professor pedir para ver no terminal (leva 20 segundos no total):**
```bash
python run.py resultados
python run.py avaliar
python run.py testar
```

---

## 5. Checklist Rápido Antes de Entrar na Defesa

- [ ] Ter o PDF [`relatorio_pathoshift_crc.pdf`](../report/relatorio_pathoshift_crc.pdf) aberto (páginas 3, 4, 5 e 6 têm as figuras principais prontas para mostrar).
- [ ] Ter o terminal aberto na pasta `Triagem-Patologia-Digital/` pronto para rodar `python run.py resultados`, `python run.py avaliar` e `python run.py testar`.
- [ ] Ter o repositório Git aberto mostrando a branch `v2-pathoshift-crc` e o histórico de commits (especialmente o commit de congelamento `fdd68f8` anterior à avaliação final).
- [ ] Conferir se o upload do arquivo `PathoShift_CRC_Entrega_Final.zip` no Moodle foi enviado antes de **07/12/2026 às 23h59**.
