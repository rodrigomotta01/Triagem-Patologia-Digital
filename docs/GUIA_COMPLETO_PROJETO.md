# Guia Completo e Explicado — Projeto PathoShift-CRC (2026/2)

**Grupo:** Rodrigo Motta · Giovane Santos de Lima Bahia · Yago Amaral Souza

Este documento explica **de ponta a ponta**, em linguagem clara e direta, como o projeto inteiro funciona: do problema e dos dados até cada algoritmo de Processamento Digital de Imagens (PDI), os testes de cegueira/anti-vazamento, a leitura dos resultados e a função de cada arquivo no repositório.

---

## 1. Qual é o problema que o projeto resolve?

Na **patologia digital**, lâminas de biópsia de tecido humano coradas com **Hematoxilina e Eosina (H&E)** são digitalizadas por scanners microscópicos em altíssima resolução e recortadas em pequenos quadrados chamados *tiles* (`224 × 224` pixels).
- **Hematoxilina** tinge os núcleos das células de **roxo/azul escuro**.
- **Eosina** tinge o citoplasma, fibras musculares e estroma de **rosa**.
- **Vidro vazio** (sem tecido) aparece **quase branco**.

**O grande desafio real (mudança de domínio / *domain shift*):** um classificador treinado em imagens "limpas" de um scanner costuma despencar quando recebe imagens de outro hospital ou com defeitos de aquisição — variação de brilho/corante, desfoque óptico, ruído do sensor da câmera ou compressão JPEG forte.

### Nossa Pergunta de Investigação
> *"Em um classificador histopatológico clássico fixo (`HSV + LBP + Estatísticas + SVM RBF`), combinar normalização cromática Reinhard com preservação de fundo (`tissue-aware`) e filtragem bilateral preservadora de bordas reduz a queda de F1-macro ($\Delta\text{F1-macro}$) sob perturbações de cor/brilho, ruído gaussiano, desfoque e compressão JPEG em comparação ao baseline sem pré-processamento (`E0`) e ao Reinhard ingênuo da Etapa 1 (`E1`)?"*

**Por que manter o classificador fixo?**
Porque em ciência, se você muda o pré-processamento **e** troca o classificador ao mesmo tempo, nunca sabe o que realmente gerou o ganho. Mantendo o extrator (129 números) e o SVM (`C=1.0, kernel="rbf", gamma="scale", seed=42`) **100% idênticos** em todos os experimentos, toda diferença medida vem **exclusivamente do PDI**.

---

## 2. Entendendo o Dataset e o Kit Oficial (`PathoShift-CRC`)

O pacote oficial da disciplina contém **11.250 imagens TIFF `224×224` RGB** (sem normalização prévia), recortadas do dataset público `NCT-CRC-HE-100K-NONORM` (Kather et al., 2018), divididas igualmente em **9 classes histopatológicas**:

| Sigla | Nome em Português | Aparência visual típica |
| :---: | :--- | :--- |
| **`ADI`** | Tecido adiposo (gordura) | Grandes vacúolos brancos (~85% branco) com paredes celulares rosadas muito finas. |
| **`BACK`** | Fundo (vidro vazio) | Lâmina quase totalmente branca (~97% branco), sem textura (nitidez baixíssima). |
| **`DEB`** | Debris / necrose | Restos celulares fragmentados em tons rosa/roxo irregulares. |
| **`LYM`** | Linfócitos | Aglomerado muito denso de núcleos redondos roxo-escuros (classe mais escura). |
| **`MUC`** | Muco | Aparência translúcida/pálida (~22% branco), com filamentos suaves rosados/lilás. |
| **`MUS`** | Músculo liso | Fibras alongadas e paralelas fortemente rosadas (eosinofílicas). |
| **`NORM`** | Mucosa normal do cólon | Glândulas organizadas com células caliciformes claras (produtoras de muco). |
| **`STR`** | Estroma | Matriz fibrosa conjuntiva rosada, parecida com músculo mas menos alinhada. |
| **`TUM`** | Epitélio tumoral | Glândulas desorganizadas, alta densidade de núcleos escuros e altíssima nitidez. |

### Como funcionam os arquivos do kit do professor
1. **`manifests/train.csv` (9.000 linhas — 1.000 por classe):** único arquivo que o código pode usar para **treinar** (tanto o normalizador de cor quanto o `StandardScaler` e o `SVM`).
2. **`manifests/validation.csv` (2.250 linhas — 250 por classe):** imagens limpas, sem sobreposição com `train.csv`. Usado para comparar os experimentos (`E0`–`E5`) e **congelar** tudo antes de testar robustez.
3. **`manifests/robustness.csv` (2.250 linhas):** **não adiciona imagens novas!** Ele aponta exatamente para as 2.250 imagens de `validation.csv` (0 do treino) e manda aplicar, em memória, uma de 4 perturbações determinísticas (com parâmetros e `seed` únicos de `20261113` a `20263362`):
   - `brightness_contrast` (`brightness=0.15;contrast=1.20` — 563 imagens): clareia e aumenta o contraste;
   - `jpeg` (`quality=35` — 563 imagens): compressão JPEG pesada criando bloquinhos `8×8`;
   - `gaussian_blur` (`sigma=1.2` — 562 imagens): borra a imagem simulando perda de foco;
   - `gaussian_noise` (`stddev=12` — 562 imagens): adiciona ruído granulado de sensor.
4. **`manifests/labels.csv` (11.250 linhas):** resumo consolidado dos rótulos de treino e validação.
5. **`evaluate_pathoshift_crc.mjs`:** script oficial em Node.js do professor. Ele recebe um manifesto e o nosso CSV de previsões (`image_id,predicted_label,confidence`), valida o formato (sem IDs faltando, duplicados ou fora de `[0, 1]`) e calcula oficialmente `accuracy`, `f1_macro`, métricas por classe e `confusion_matrix`.

---

## 3. Aproveitamento da Etapa 1 e os 7 Bugs Corrigidos

Mantivemos o repositório da Etapa 1 (`Triagem-Patologia-Digital`) na branch `v2-pathoshift-crc` com todo o histórico Git preservado. Na auditoria técnica do código antigo, encontramos **7 falhas reais**, todas corrigidas nesta versão:

1. **Vazamento no `outputs/evaluation_results.json` antigo:** o arquivo antigo avaliava `625` imagens por classe (o dataset inteiro de 5.000 imagens, incluindo o treino!), inflando o F1 de `0,9179` para `0,9639`. Todos os artefatos antigos do Kather foram removidos.
2. **Bug do `ReinhardNormalizer` em `images[0]` e sem proteção de fundo:** como o `train.csv` vem ordenado alfabeticamente, **`images[0]` é uma imagem da classe `ADI` (quase toda branca!)**. O Reinhard ingênuo da Etapa 1 (`E1`) tentava puxar todas as lâminas para o branco da gordura (desbotando `TUM` e `LYM`) e, ao dividir por desvio padrão quase zero em `BACK`, **explodia ruído colorido em cima do vidro vazio** (ver `outputs/figures/pdi_before_after_comparison.png`).
3. **Bug do canal Hue (`[0, 256]` vs. `[0, 180]`):** no OpenCV, o canal Hue vai só até `179`, mas o código antigo fatiava de `0` a `256`, desperdiçando ~30% dos bins do histograma. Na v2, o HSV é normalizado em `[0, 1]` aproveitando 100% da resolução cromática.
4. **Módulo `quality.py` não utilizado:** era importado no `cli.py`, mas nunca chamado. Agora ele alimenta a EDA, a proteção de fundo do Reinhard `tissue-aware` e a ablação `E4q`.
5. **Desincronização treino–inferência em `cmd_predict`:** o comando antigo ignorava o YAML de features, tinha caminho fixo do Kather e pulava imagens com erro silenciosamente. Agora tudo fica empacotado num único arquivo **`PathoShiftBundle` (`.joblib`)** com erro explícito se qualquer imagem falhar.
6. **Carregamento integral em RAM e incoerência do `SVC.predict()`:** substituído por leitura em *streaming* (pico de RAM `< 400 MB`) e predição coerente via `argmax(predict_proba)` (evitando que a calibração de Platt do SVM produza um rótulo diferente da maior probabilidade).
7. **Portabilidade total CPU-only:** toda a matemática de PDI foi unificada em `NumPy + SciPy + scikit-image + Pillow` (`src/pathoshift/utils/image_ops.py`), removendo dependência de bibliotecas gráficas X11/Qt e operando CIELAB em `float32` sem quantização de 8 bits.

---

## 4. Como Cada Algoritmo Funciona (Explicação Didática)

### 4.1 Análise de Qualidade (`preprocessing/quality.py`)
- **`detect_background(image)`:** converte os pixels para escala de cinza e calcula a fração de pixels quase brancos ($\ge 220$). Gera `white_ratio` entre `0` e `1`. Na nossa EDA sobre `train.csv`, descobrimos que `BACK` tem **96,8%** branco e `ADI` tem **84,9%**, enquanto as 7 classes de tecido denso ficam todas abaixo de **22%**.
- **`assess_focus(image)`:** aplica o operador **Laplaciano** (segunda derivada espacial, que destaca bordas nítidas) e mede sua variância. Fundo liso (`BACK`) tem mediana **4,2**, enquanto tumor (`TUM`, cheio de núcleos) tem **1.280,1**.
- **`estimate_noise_level(image)`:** estimador de Immerkaer (1996) baseado na convolução de uma máscara Laplaciana 3×3 para medir ruído de alta frequência.

### 4.2 Filtro Bilateral Preservador de Bordas (`preprocessing/filters.py`)
Um filtro gaussiano comum suaviza ruído, mas **borra as bordas dos núcleos celulares**, destruindo a informação diagnóstica. O **filtro bilateral** (`win_size=5, sigma_color=35/255, sigma_spatial=35`) resolve isso usando dois pesos simultâneos:
- **Peso espacial:** pixels fisicamente próximos influenciam mais;
- **Peso fotométrico (de cor):** pixels com cor parecida se misturam, mas se houver um salto brusco de cor (ex.: borda de um núcleo roxo contra fundo rosa), o peso cai quase a zero e a borda é **preservada**!
- **Por que aplicamos ANTES do Reinhard?** Porque se normalizássemos a cor antes de limpar o ruído gaussiano, o ruído contaminaria o cálculo do desvio padrão $\sigma_{\text{src}}$ da imagem e poderia ser amplificado.

### 4.3 Normalização Cromática Reinhard `tissue-aware` (`preprocessing/color_norm.py`)
1. Converte RGB para **CIELAB (`float32`)**, onde o brilho ($L^*$) é separado das cores ($a^*$ verde–vermelho, $b^*$ azul–amarelo).
2. **No treino (`fit_from_images`, somente `train.csv`):** sorteia até 200 imagens (`seed=42`), ignora tiles com `white_ratio >= 0.85` **olhando apenas os pixels** (nunca o rótulo!) e calcula a **mediana** de média ($\mu_{\text{target}}$) e desvio ($\sigma_{\text{target}}$) em CIELAB. A mediana evita distorção por outliers.
3. **Na transformação (`transform`):**
   - Se a imagem tiver `white_ratio >= 0.85` (vidro vazio), devolve a imagem **intacta** (não pinta `BACK` de roxo!).
   - Caso contrário, alinha a cor da imagem à referência usando ganho limitado (*clamping* em `[0.5, 2.0]`):
     $$I_{\text{norm}}[c] = (I_{\text{src}}[c] - \mu_{\text{src}}[c]) \cdot \text{clip}\!\left(\frac{\sigma_{\text{target}}[c]}{\sigma_{\text{src}}[c]},\, 0{,}5,\, 2{,}0\right) + \mu_{\text{target}}[c]$$

### 4.4 CLAHE em $L^*$ (Ablação `E5`)
Equalização adaptativa de histograma com limite de contraste apenas no canal de luminosidade $L^*$. Testamos em `E5` (`Bilateral + CLAHE`) para comparar contra Reinhard: CLAHE foi ligeiramente melhor em `brightness_contrast` (`0,7195` vs `0,6807`), mas perdeu no geral (`0,8066` vs `0,8123`), perdeu em `blur`, `noise` e `jpeg`, e foi **44% mais lento** (`205,5 s` vs `142,5 s`).

### 4.5 Extração de Features (129 números — `features/extractor.py`)
Cada tile `224 × 224 × 3` (150.528 valores) é resumido em **129 descritores interpretáveis**:
- **Histograma HSV (96 dims):** 32 faixas para Matiz (H), 32 para Saturação (S) e 32 para Brilho (V), normalizados para somar 1. Captura a assinatura de cor H&E.
- **LBP Uniforme — *Local Binary Pattern* (26 dims):** compara cada pixel em cinza com $P=24$ vizinhos num círculo de raio $R=3$, medindo microtextura celular (granulado, fibroso, liso) de forma invariante a rotação e a mudanças monotônicas de brilho.
- **Estatísticas Globais + Entropia (7 dims):** média e desvio padrão de R, G, B (6 valores) + **Entropia de Shannon** em cinza (1 valor, mede complexidade/desordem do tecido).

### 4.6 Classificador (`StandardScaler` + `SVM RBF` — `models/classical.py`)
- **`StandardScaler`:** ajusta todas as 129 features para média `0` e desvio `1` (calculado só em `train.csv`), impedindo que médias RGB (`0..255`) esmaguem histogramas (`0..1`).
- **`SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", probability=True, random_state=42)`:** encontra fronteiras não-lineares de margem máxima entre as 9 classes e estima probabilidades calibradas.
- **Coerência garantida (`predict_with_confidence`):** `predicted_label` é sempre `classes_[argmax(proba)]` e `confidence = max(proba)`, cumprindo exatamente o contrato do enunciado.

---

## 5. Garantias Anti-Vazamento e Leitura 100% Cega

Este foi um ponto central de engenharia e validação:

1. **Somente leitura no dataset oficial:** nenhum script cria, altera ou renomeia qualquer arquivo dentro de `data/pathoshift-crc/`.
2. **Bloqueio de treino (`load_train_manifest`):** levanta erro imediato se receber qualquer arquivo cujo nome contenha `validation` ou `robustness`, ou se qualquer linha não tiver `split == "train"`.
3. **Arquitetura *Pure-Pixel* (leitura 100% cega):**
   - `load_inference_manifest()` **descarta a coluna `label` na leitura** — o objeto `InferenceRecord` sequer possui atributo `label`.
   - `read_image_rgb()` converte o TIFF em `np.ndarray (224, 224, 3) uint8` puro, removendo 100% dos metadados/EXIF.
   - `preprocessor.transform()`, `extract_all_features()` e `model.predict_with_confidence()` **aceitam apenas `np.ndarray` de pixels** — é impossível que o caminho (`.../ADI/...`), o `image_id` (`robust_ADI_...`) ou o rótulo entrem na decisão.
   - Os campos `perturbation`, `parameters` e `seed` de `robustness.csv` são usados **apenas para gerar os pixels perturbados em memória** e descartados logo depois; o modelo não sabe qual perturbação foi aplicada.
   - **Prova automatizada (`test_blind_inference_invariance` em `tests/test_pipeline.py`):** copia as imagens para uma pasta plana anônima (`anon_0000.tif`, sem subpastas de classe), gera um CSV **sem a coluna `label`**, com `image_id` aleatórios e **ordem embaralhada**, e comprova que `(predicted_label, confidence)` são **bit a bit idênticos** aos do manifesto normal!
4. **Congelamento criptográfico (`outputs/freeze_record.json`):** `compare-val` roda apenas em `validation.csv` e grava os hashes **SHA-256** de todos os YAMLs e `.joblib` (commitados em `fdd68f8`). Ao rodar `evaluate-final` sobre `robustness.csv`, o código verifica todos os 14 hashes e **recusa rodar** se qualquer arquivo tiver sido modificado depois!

---

## 6. Leitura Guiada dos Resultados e Análise de Erros

### Por que a Proposta `E4` venceu com tanta folga?
Olhando a tabela por perturbação, a resposta fica cristalina:
- **`E0` (sem PDI)** vai muito bem na validação limpa (`0,9353`), mas desaba em brilho/contraste (`0,2459`) e ruído (`0,3597`), caindo para **`0,5648`** no geral ($\Delta\text{F1} = +0{,}3705$).
- **`E2` (só Reinhard `tissue-aware`)** salva brilho/contraste (`0,6000`), mas continua vulnerável a ruído (`0,5290`) $\to$ geral **`0,6926`**.
- **`E3` (só Bilateral)** salva ruído (`0,7874`) e desfoque (`0,7864`), mas colapsa totalmente em brilho/contraste (`0,1259`) $\to$ geral **`0,6727`**.
- **`E4` (Bilateral + Reinhard `tissue-aware`)** junta os dois mundos e cria **sinergia super-aditiva**: vence `E2` e `E3` em **todas as 4 perturbações** (`B/C = 0,6807`, `Blur = 0,8383`, `Noise = 0,7979`, `JPEG = 0,9117`), atingindo **`0,8123`** de F1-macro (**+24,75 pp** sobre `E0`, queda $\Delta\text{F1}$ reduzida em **69,3%**, de `0,3705` para `0,1136`).
- Em relação a `E0`, `E4` **recuperou 622 imagens** que `E0` errava e regrediu em apenas 49 (**saldo líquido de +573 acertos** em 2.250 imagens), melhorando **todas as 9 classes** entre +11,0 pp e +31,2 pp!

### Onde o modelo ainda erra (análise honesta)
Nos 423 erros de `E4` em `robustness.csv` (taxa de erro 18,8%; 135 erros com confiança $\ge 80\%$), há 3 padrões claros:
1. **`ADI` $\to$ `BACK` (43% dos tiles de `ADI`):** como gordura já é ~85% branca, sob `brightness_contrast` (`+15%` brilho, `1,2×` contraste) suas paredes finas estouram perto de 255, elevando `white_ratio` acima do limiar de 85% e fazendo o tile parecer vidro vazio (`BACK`, que teve recall de 98%).
2. **`TUM` $\to$ `NORM` (15%) e `NORM` $\to$ `MUC` (9%):** ambos são epitélios glandulares de cólon; sob desfoque gaussiano, a perda de nitidez dos núcleos aproxima o padrão textural de tumor e mucosa normal (que contém células produtoras de muco).
3. **`MUS` $\to$ `STR` (11%):** músculo liso e estroma são ambos tecidos fibrosos rosados; sob compressão JPEG (`quality=35`), a perda de microtextura direcional dificulta separá-los por LBP local.

---

## 7. Mapa Completo dos Arquivos do Repositório

```text
Triagem-Patologia-Digital/
├── README.md                              # Documentação principal (reprodutibilidade, resultados, comandos)
├── requirements.txt / setup.py            # Dependências CPU-only (scikit-learn==1.9.1 fixado)
├── PathoShift_CRC_Entrega_Final.zip       # Pacote final validado para upload no Moodle (43,81 MiB)
├── configs/                               # YAMLs dos 7 experimentos (E0..E5, seed=42)
├── data/pathoshift-crc/                   # Pacote oficial (SOMENTE LEITURA, ignorado pelo Git e pelo .zip)
├── docs/
│   ├── archive_etapa1/                    # Documentos originais arquivados da Etapa 1
│   ├── GUIA_COMPLETO_PROJETO.md           # Este guia explicativo completo
│   ├── GUIA_APRESENTACAO_DEFESA.md        # Roteiro e perguntas/respostas para a defesa oral
│   └── GUIA_DE_USO_COMO_RODAR.md          # Manual passo a passo de instalação e execução
├── models/                                # 7 bundles treinados (.joblib, ~1,6 MiB cada)
├── notebooks/01_eda.ipynb                 # Notebook interativo de EDA sobre train.csv
├── outputs/
│   ├── predictions_validation.csv         # CSV oficial da proposta E4 em validation.csv
│   ├── predictions_robustness.csv         # CSV oficial da proposta E4 em robustness.csv
│   ├── official_metrics_validation.json   # Saída oficial do evaluate_pathoshift_crc.mjs (validação)
│   ├── official_metrics_robustness.json   # Saída oficial do evaluate_pathoshift_crc.mjs (robustez)
│   ├── freeze_record.json                 # Hashes SHA-256 gerados ANTES de ler robustness.csv
│   ├── final_evaluation_summary.json      # Consolidação completa de ablação, erros e tempos
│   ├── eda_train_stats.json               # Estatísticas da EDA sobre train.csv
│   ├── ablation/                          # Predições e métricas de cada experimento E0..E5
│   └── figures/                           # 11 figuras prontas (EDA, PDI, ablação, CM, acertos/falhas)
├── report/
│   ├── relatorio_pathoshift_crc.typ       # Fonte Typst do relatório
│   └── relatorio_pathoshift_crc.pdf       # Relatório final PDF (6 páginas + Referências/Apêndice)
├── scripts/
│   ├── verify_package.py                  # Auditoria somente leitura dos 11.250 TIFFs e 4 CSVs
│   ├── generate_eda.py                    # Gera estatísticas e figuras de EDA sobre train.csv
│   ├── create_sample_dataset.py           # Gera mini-pacote sintético para testes rápidos
│   └── build_submission_zip.py            # Empacota e valida automaticamente o .zip final
├── src/pathoshift/
│   ├── config.py                          # Dataclasses de configuração YAML
│   ├── cli.py                             # CLI completa (describe, verify, train, infer, compare-val, evaluate-final)
│   ├── data/{loader.py, perturbations.py} # Streaming somente leitura, bloqueio anti-vazamento e perturbações
│   ├── preprocessing/{quality.py, color_norm.py, filters.py} # Qualidade, Reinhard tissue-aware, CLAHE, Bilateral
│   ├── features/extractor.py              # HSV corrigido + LBP uniforme + RGB/Entropia (129 dims)
│   ├── models/classical.py                # SVMBaseline + PathoShiftBundle + argmax(proba)
│   ├── evaluation/{metrics.py, error_analysis.py} # Contrato CSV, ΔF1, Node evaluator, galerias visuais
│   └── utils/{image_ops.py, reproducibility.py, timing.py} # PDI portável, seeds, hardware, SHA-256
└── tests/test_pipeline.py                 # 10 testes (funcionais, anti-vazamento, cegueira total, congelamento)
```
