// Relatório Técnico — PathoShift Mini Challenge (PathoShift-CRC, 2026/2)
#set document(
  title: "PathoShift-CRC: Normalização Cromática Tissue-Aware e Filtragem Bilateral para Robustez em Classificação Histopatológica Clássica",
  author: "Rodrigo Motta",
)
#set page(
  paper: "a4",
  margin: (top: 1.75cm, bottom: 1.75cm, left: 1.75cm, right: 1.75cm),
  numbering: "1 / 1",
  footer: context [
    #set text(size: 7.5pt, fill: luma(100))
    PathoShift Mini Challenge (`PathoShift-CRC`) — Processamento de Imagens 2026/2 (UFRRJ)
    #h(1fr)
    Página #counter(page).display("1 / 1", both: true)
  ],
)
#set text(lang: "pt", size: 9pt, font: "New Computer Modern")
#set par(justify: true, leading: 0.55em, spacing: 0.65em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => {
  v(0.55em)
  text(size: 11pt, weight: "bold", fill: rgb("#1a365d"), it)
  v(0.2em)
}
#show heading.where(level: 2): it => {
  v(0.35em)
  text(size: 9.5pt, weight: "bold", fill: rgb("#2b6cb0"), it)
  v(0.15em)
}
#show figure.caption: it => text(size: 7.8pt, fill: luma(65), it)
#show table: set text(size: 7.8pt)

// Cabeçalho acadêmico compacto
#align(center)[
  #text(size: 13pt, weight: "bold", fill: rgb("#1a365d"))[
    Normalização Cromática #emph[Tissue-Aware] e Filtragem Bilateral para Robustez sob Perturbações em Histopatologia Digital (`PathoShift-CRC`)
  ]
  #v(0.35em)
  #text(size: 9pt)[
    *Rodrigo Motta* — Processamento de Imagens (2026/2) — Universidade Federal Rural do Rio de Janeiro (UFRRJ) \
    #text(size: 8pt, fill: luma(80))[Repositório base aproveitado da Etapa 1: `Triagem-Patologia-Digital` (branch `v2-pathoshift-crc`) | Execução 100% CPU-only | Seed: `42`]
  ]
]
#line(length: 100%, stroke: 0.6pt + rgb("#2b6cb0"))
#v(0.3em)

#rect(fill: rgb("#edf2f7"), stroke: (left: 3pt + rgb("#2b6cb0")), inset: 7pt, radius: 2pt, width: 100%)[
  *Resumo.* Investigamos se pré-processamento clássico interpretável reduz a queda de desempenho ($Delta "F1-macro"$) de um classificador histopatológico fixo (`HSV + LBP + Estatísticas + SVM RBF`) sob perturbações de cor/brilho, desfoque gaussiano, ruído gaussiano e compressão JPEG no pacote oficial `PathoShift-CRC` (9 classes, 11.250 tiles `224×224`). Em um estudo de ablação rigorosamente controlado e congelado criptograficamente antes de qualquer leitura de `robustness.csv`, a proposta declarada *a priori* (`E4`: filtro bilateral leve + normalização Reinhard *tissue-aware* com proteção de fundo baseada apenas em pixels e *clamping* de ganho) elevou o F1-macro em robustez de *0,5648* (baseline cru `E0`) e *0,6636* (Reinhard ingênuo da Etapa 1 `E1`) para *0,8123* (+24,75 pontos percentuais sobre `E0`), reduzindo $Delta "F1-macro"$ em *69,3%* (de `+0,3705` para `+0,1136`), com inferência CPU-only em *142,5 s* ($<< 600$ s) e artefato serializado de *1,62 MiB*.
]

= Objetivo e Pergunta de Investigação

Sistemas de triagem em patologia digital sofrem degradação acentuada quando submetidos a variações de coloração hematoxilina–eosina (H&E), iluminação de scanner, desfoque óptico, ruído de sensor e artefatos de compressão. O objetivo deste trabalho é evoluir o pipeline clássico desenvolvido na Etapa 1 (`Triagem-Patologia-Digital`) para o protocolo oficial do *PathoShift Mini Challenge* (`PathoShift-CRC`), respondendo à seguinte *Pergunta de Investigação*:

#quote(block: true)[
  *"Em um classificador histopatológico clássico fixo (`HSV + LBP + Estatísticas + SVM RBF`), combinar normalização cromática Reinhard com preservação de fundo (`tissue-aware`) e filtragem bilateral preservadora de bordas reduz a queda de F1-macro ($Delta "F1-macro"$) sob perturbações de cor/brilho, ruído gaussiano, desfoque e compressão JPEG em comparação ao baseline sem pré-processamento (`E0`) e ao Reinhard ingênuo da Etapa 1 (`E1`)?"*
]

Para responder de modo causal e auditável, mantemos o extrator de características (129 dimensões) e os hiperparâmetros do classificador estritamente fixos em todos os experimentos, variando apenas a etapa de processamento digital de imagens (PDI).

= Dados, Partições e Análise Exploratória (EDA)

O conjunto `PathoShift-CRC` é um subconjunto curado de 11.250 tiles `224×224` TIFF RGB (sem normalização prévia) derivado do `NCT-CRC-HE-100K-NONORM` (Kather et al., 2018), distribuído em *9 classes histopatológicas* balanceadas: `ADI` (tecido adiposo), `BACK` (fundo/vidro vazio), `DEB` (debris/necrose), `LYM` (linfócitos), `MUC` (muco), `MUS` (músculo liso), `NORM` (mucosa normal), `STR` (estroma) e `TUM` (epitélio tumoral). A auditoria somente leitura (`verify_package.py`) confirmou:
- *`train.csv`*: 9.000 tiles (1.000/classe), uso exclusivo para ajuste de pré-processamento, escalonamento e treino do SVM;
- *`validation.csv`*: 2.250 tiles (250/classe), 0 sobreposição com `train.csv`, usado para comparação controlada e congelamento;
- *`robustness.csv`*: 2.250 especificações determinísticas aplicadas em memória às 2.250 imagens de `validation.csv` (0 do treino), equilibradas entre `brightness_contrast` (`brightness=0.15;contrast=1.20`, $n=563$), `jpeg` (`quality=35`, $n=563$), `gaussian_blur` (`sigma=1.2`, $n=562$) e `gaussian_noise` (`stddev=12`, $n=562$), com *seeds* únicas (`20261113`–`20263362`);
- *Integridade*: todos os 11.250 TIFFs verificados com dimensão exata `224×224` e 0 arquivos corrompidos.

A EDA foi executada *exclusivamente sobre `train.csv`* (amostra estratificada de 150 tiles/classe, $n=1.350$) para impedir qualquer vazamento. Como mostram as Figuras 1 e 2, duas propriedades físicas governam o problema: (i) `BACK` apresenta média de *96,8%* de pixels quase brancos ($>= 220$) com variância do Laplaciano mediana de apenas *4,24*, e `ADI` apresenta *84,9%* de área branca (vacúolos lipídicos) com nitidez moderada (*172,3*); (ii) todas as 7 classes de tecido denso apresentam fração branca $< 22\%$ (0% marcadas acima do limiar de 85%, exceto 0,67% em `DEB`) e nitidez elevada (488 a 1.280, máxima em `TUM` devido à alta densidade nuclear).

#grid(
  columns: (1.05fr, 1.35fr),
  gutter: 8pt,
  figure(
    image("../outputs/figures/eda_classes_mosaic.png", width: 100%),
    caption: [Mosaico das 9 classes (`train.csv`, `224×224`) com fração de pixels brancos e foco (Laplaciano).],
  ),
  figure(
    image("../outputs/figures/eda_quality_by_class.png", width: 100%),
    caption: [Fração de fundo branco e variância do Laplaciano por classe (`train.csv`). O limiar de 85% separa `BACK`/`ADI` dos 7 tecidos densos.],
  ),
)

*Reconhecimento obrigatório de limitação da partição:* conforme especificado no enunciado, o dataset de origem não disponibiliza identificador individual de paciente por tile; portanto, a divisão treino–validação é estratificada *por tile*, podendo haver tiles de uma mesma lâmina/paciente em ambas as partições. Assim, os resultados representam *desempenho experimental em benchmark controlado* e não substituem validação clínica por paciente.

= Aproveitamento da Etapa 1 e Correções Realizadas

O repositório original da Etapa 1 (`Triagem-Patologia-Digital`, construído sobre Kather 2016 com 8 classes `150×150`) foi mantido integralmente na branch `v2-pathoshift-crc` como base arquitetural (`SVMBaseline`, `ReinhardNormalizer`, `quality.py`, `extractor.py`, CLI modular). Uma auditoria sistemática do código legado identificou *7 falhas concretas*, todas corrigidas nesta entrega:
1. *Vazamento nos resultados antigos (`outputs/evaluation_results.json`)*: o arquivo anterior reportava suporte de 625/classe (todo o dataset, incluindo treino), inflando o F1-macro para 0,9639 frente ao teste real de 0,9179; todos os artefatos legados do Kather foram removidos e substituídos pelo protocolo oficial de manifestos CSV.
2. *Reinhard ajustado em uma única imagem (`images[0]`) sem proteção de fundo nem clamping*: como `train.csv` é ordenado alfabeticamente, `images[0]` pertence à classe `ADI` (predominantemente branca!). O Reinhard ingênuo (`E1`) "lavava" tecidos densos (`TUM`, `LYM`) para cinza claro e explodia ruído de quantização em `BACK` ao dividir por $sigma_"src" approx 0$ (Figura 3).
3. *Bug do intervalo do canal Hue (`[0, 256]` vs. `[0, 180]`)*: ~30% dos bins do histograma Hue ficavam permanentemente zerados; migrado para espaço HSV normalizado em `[0, 1]` cobrindo 100% do espectro cromático.
4. *`quality.py` importado mas não utilizado*: agora integrado à proteção de fundo do Reinhard *tissue-aware*, à EDA e à ablação opcional `E4q`.
5. *Desincronização treino–inferência em `cmd_predict`*: o comando antigo ignorava `FeatureConfig`, continha caminho fixo do Kather e pulava imagens com erro silenciosamente; substituído pelo artefato único `PathoShiftBundle` (`.joblib`) com verificação estrita.
6. *Carregamento integral em RAM e não-coerência de confiança*: substituído por leitura em *streaming* e derivação coerente de `(predicted_label, confidence)` diretamente de `argmax`/`max` de `predict_proba()` (evitando divergência da calibração de Platt no `SVC`).
7. *Dependências portáveis CPU-only*: operações de PDI centralizadas em `NumPy + SciPy + scikit-image + Pillow`, eliminando dependência de bibliotecas gráficas X11/Qt e garantindo execução reprodutível em Linux, Windows e ARM64.

= Metodologia de PDI e Protocolo Experimental

== Cadeia de Pré-processamento Proposta (`E4`)
A proposta principal (*declarada a priori* antes de qualquer avaliação) combina duas etapas complementares em ordem fixa sobre pixels RGB `uint8` (`224×224×3`):
1. *Filtragem Bilateral Preservadora de Bordas (etapa espacial):* suaviza ruído gaussiano aditivo e artefatos de blocos JPEG `8×8` preservando bordas celulares de alta frequência (`win_size=5`, $sigma_"color"=35/255$, $sigma_"spatial"=35$). Aplicada *antes* da normalização cromática para evitar que o ruído contamine a estimativa de $sigma_"src"$.
2. *Normalização Cromática Reinhard `tissue-aware` em CIELAB `float32` (etapa fotométrica):*
   - *Ajuste (`fit_from_images`, somente `train.csv`):* amostra deterministicamente até 200 tiles de treino (`seed=42`), descarta tiles de fundo branco *exclusivamente pelos pixels* (`white_ratio >= 0,85`, nunca por rótulo/pasta) e calcula a *mediana* de $mu_"target"$ e $sigma_"target"$ em CIELAB (`L*`, `a*`, `b*`), conferindo robustez a outliers;
   - *Transformação (`transform`):* se `white_ratio >= 0,85`, preserva o tile intacto (protegendo `BACK` contra coloração roxa espúria); caso contrário, aplica transferência estatística $I_"norm"[c] = (I_"src"[c] - mu_"src"[c]) dot "clip"(sigma_"target"[c] / sigma_"src"[c], 0.5, 2.0) + mu_"target"[c]$, impedindo amplificação explosiva de ruído em regiões planas.

#figure(
  image("../outputs/figures/pdi_before_after_comparison.png", width: 80%),
  caption: [Efeito visual do pré-processamento sobre tiles reais de `train.csv`: o Reinhard ingênuo da Etapa 1 (`E1`) corrompe `BACK` com ruído amplificado e desbota `TUM`/`LYM` por usar `images[0]` (`ADI`), enquanto `E4` preserva `BACK` intacto e padroniza os tecidos preservando núcleos celulares.],
)

== Extrator Fixo, Classificador e Matriz de Ablação Controlada
Para isolar estritamente o efeito do PDI, todos os experimentos (`E0`–`E5`) fixam: `seed=42`, extrator clássico de *129 dimensões* — Histograma HSV (`32×3 = 96`), *Local Binary Pattern* uniforme (`R=3, P=24`, 26 bins), médias/desvios RGB (6) e Entropia de Shannon (1) — seguido de `StandardScaler` + `SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", probability=True, random_state=42)`. A matriz controlada testa:
- *`E0`*: Baseline puro (sem PDI);
- *`E1`*: Baseline reaproveitado da Etapa 1 (`reinhard_naive` ajustado em `images[0]`, sem proteção de fundo nem *clamping*);
- *`E2`*: Ablação A — apenas `reinhard_tissue_aware`;
- *`E3`*: Ablação B — apenas `bilateral` leve;
- *`E4`*: *Proposta principal (A + B)* — `bilateral` + `reinhard_tissue_aware` (mesmas 129 features);
- *`E4q`* *(extra)*: `E4` + 2 features de qualidade (`white_ratio`, $ln(1 + "var"_"Lap")$, 131 dims) — isola o efeito das features de qualidade;
- *`E5`* *(extra)*: `bilateral` + `clahe_lab` no canal $L^*$ — compara normalização adaptativa local contra Reinhard.

== Protocolo Anti-Vazamento, Leitura Cega e Transparência das Perturbações
Cinco salvaguardas programáticas — verificadas por 10 testes automatizados em `tests/test_pipeline.py` — garantem rigor metodológico: (1) acesso *somente leitura* a `data/pathoshift-crc/`; (2) `load_train_manifest()` recusa qualquer caminho contendo `validation` ou `robustness` e exige `split == "train"`; (3) *Pure-Pixel Pipeline*: `load_inference_manifest()` descarta a coluna `label` (o objeto `InferenceRecord` não possui atributo de rótulo), `read_image_rgb()` entrega apenas o array `uint8` sem metadados e todas as funções de PDI/predição aceitam *apenas* `np.ndarray` (validado pelo teste `test_blind_inference_invariance`, que move imagens para pasta plana anônima `anon_*.tif`, remove `label`, gera IDs aleatórios, embaralha linhas e comprova predições *bit a bit idênticas*); (4) *congelamento criptográfico*: `compare-val` roda apenas em `validation.csv` e grava `outputs/freeze_record.json` (hashes SHA-256 de todos os YAMLs e bundles + commit Git `e900374` / `fdd68f8`) *antes* de qualquer leitura de `robustness.csv`; `evaluate-final` recusa executar se qualquer hash divergir; (5) os campos `perturbation`, `parameters` e `seed` servem exclusivamente para gerar os pixels perturbados em memória e são descartados antes do pré-processador (o classificador não sabe qual perturbação foi aplicada).

*Nota sobre fórmulas de perturbação:* como o enunciado fornece os nomes, parâmetros e *seeds* sem fixar uma única equação, adotamos implementações determinísticas padrão documentadas em `perturbations.py`: `brightness_contrast` via $"clip"(c dot (I - 127.5) + 127.5 + b dot 255, 0, 255)$; `jpeg` via Pillow RGB `quality=35`; `gaussian_blur` via filtro gaussiano isotrópico $sigma=1.2$; e `gaussian_noise` via ruído aditivo $cal(N)(0, 12^2)$ com `np.random.default_rng(seed)`.

= Resultados Experimentais, Ablação e Custo Computacional

Todas as métricas oficiais foram computadas pelo avaliador oficial da disciplina (`node evaluate_pathoshift_crc.mjs`). A Tabela 1 consolida os 7 experimentos congelados, e as Figuras 4 e 5 detalham a queda $Delta "F1-macro"$ e o comportamento em cada perturbação.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right, right, right, right),
    stroke: 0.4pt + luma(180),
    fill: (_, row) => if row == 0 { rgb("#1a365d") } else if row == 5 { rgb("#e6fffa") } else if calc.odd(row) { rgb("#f7fafc") } else { white },
    table.header(
      text(fill: white, weight: "bold")[Exp.],
      text(fill: white, weight: "bold")[Val F1],
      text(fill: white, weight: "bold")[Rob Acc],
      text(fill: white, weight: "bold")[Rob F1],
      text(fill: white, weight: "bold")[$Delta$F1],
      text(fill: white, weight: "bold")[B/C],
      text(fill: white, weight: "bold")[Blur],
      text(fill: white, weight: "bold")[Noise],
      text(fill: white, weight: "bold")[JPEG],
      text(fill: white, weight: "bold")[Inf. Rob],
    ),
    [`E0`: Raw (Baseline)], [0,9353], [0,5573], [0,5648], [+0,3705], [0,2459], [0,6338], [0,3597], [0,8539], [97,9 s],
    [`E1`: Reinh. Ingênuo], [0,9188], [0,6644], [0,6636], [+0,2552], [0,5839], [0,7526], [0,4779], [0,7831], [151,2 s],
    [`E2`: Reinh. Tissue], [0,9139], [0,6982], [0,6926], [+0,2213], [0,6000], [0,7054], [0,5290], [0,8645], [129,3 s],
    [`E3`: Bilateral], [0,9347], [0,6436], [0,6727], [+0,2620], [0,1259], [0,7864], [0,7874], [0,8063], [106,9 s],
    [*`E4`: Proposta A+B*], [*0,9259*], [*0,8120*], [*0,8123*], [*+0,1136*], [*0,6807*], [*0,8383*], [*0,7979*], [*0,9117*], [*142,5 s*],
    [`E4q`: E4 + Qualidade], [0,9286], [0,8116], [0,8117], [+0,1168], [0,6807], [0,8351], [0,7980], [0,9152], [160,6 s],
    [`E5`: Bilat. + CLAHE], [0,9339], [0,8093], [0,8066], [+0,1273], [0,7195], [0,7911], [0,7854], [0,8988], [205,5 s],
  ),
  caption: [Resultados oficiais da ablação controlada (`evaluate_pathoshift_crc.mjs`). Validação e Robustez possuem 2.250 amostras cada. `B/C` = `brightness_contrast`; `Inf. Rob` = tempo total de inferência CPU-only em `robustness.csv`.],
)

*Principais achados quantitativos:*
- *Colapso do baseline (`E0`):* embora alcance 0,9353 na validação limpa, `E0` desaba para *0,5648* sob perturbação ($Delta "F1" = +0,3705$, queda relativa de 39,6%), falhando severamente em `brightness_contrast` (0,2459) e `gaussian_noise` (0,3597).
- *Efeito real da correção da Etapa 1 (`E2` vs. `E1`):* corrigir a referência por mediana e proteger o fundo eleva o F1-macro em robustez de 0,6636 (`E1`) para 0,6926 (`E2`) e corrige o prejuízo em JPEG (`0,7831` $->$ `0,8645`).
- *Sinergia super-aditiva da Proposta `E4` (A + B):* isoladamente, `E2` (Reinhard *tissue-aware*) recupera cor/brilho (`0,6000`) mas sofre com ruído (`0,5290`), enquanto `E3` (bilateral) recupera ruído (`0,7874`) e desfoque (`0,7864`) mas colapsa em brilho/contraste (`0,1259`). Combinados em `E4`, *superam ambos os componentes isolados em todas as 4 perturbações*, atingindo *0,8123* de F1-macro (*+24,75 pp* sobre `E0` e *+14,87 pp* sobre `E1`) e reduzindo $Delta "F1-macro"$ em *69,3%* (`+0,3705` $->$ `+0,1136`), com custo de apenas `-0,94 pp` na validação limpa.
- *Ablações extras (`E4q` e `E5`):* adicionar `white_ratio` e foco (`E4q`) elevou levemente a validação limpa (`+0,27 pp`), sem ganho em robustez (`0,8117`). Já `E5` (CLAHE + Bilateral) superou `E4` apenas em brilho/contraste (`0,7195` vs. `0,6807`), mas ficou atrás em F1-macro geral (`0,8066`), $Delta "F1"$ (`+0,1273`), desfoque, ruído, JPEG e foi *44% mais lento* (`205,5 s` vs. `142,5 s`).

#grid(
  columns: (1.15fr, 1fr),
  gutter: 8pt,
  figure(
    image("../outputs/figures/ablation_val_vs_robustness.png", width: 100%),
    caption: [Comparação de F1-macro (Validação vs. Robustez) e queda $Delta "F1-macro"$ nos 7 experimentos congelados.],
  ),
  figure(
    image("../outputs/figures/robustness_by_perturbation.png", width: 100%),
    caption: [Desempenho desagregado por perturbação, evidenciando a sinergia complementar entre Bilateral e Reinhard *tissue-aware*.],
  ),
)

*Custo computacional e hardware:* toda a execução ocorreu *100% em CPU-only* (ARM64 8 núcleos, 11,18 GiB RAM, *sem GPU*). Para `E4`, o treino do SVM levou $approx$ 16 s (extração de 9.000 imagens em streaming; pico de RAM $< 400$ MB), a inferência levou *139,1 s* (validação) e *142,5 s* (robustez) — mais de *4× abaixo do limite de 600 s* — e o bundle `e4_proposal_full.joblib` ocupa apenas *1,62 MiB* ($<< 500$ MiB).

= Análise de Erros, Exemplos Visuais e Interpretação Qualitativa

Em `robustness.csv`, `E4` obteve *622 casos recuperados* (em que `E0` errava e `E4` passou a acertar) contra apenas *49 regressões* (saldo líquido de *+573 acertos* em 2.250 imagens). Todas as 9 classes melhoraram em robustez entre *+11,0 pp* e *+31,2 pp* (Tabela 2), com destaque para `LYM` (`0,9577`, queda mínima de `0,0163`), `DEB` (`+31,22 pp`) e `TUM` (`0,5445` $->$ `0,8291`, `+28,46 pp`).

#grid(
  columns: (0.95fr, 1.05fr),
  gutter: 8pt,
  figure(
    table(
      columns: (auto, auto, auto, auto, auto),
      align: (left, right, right, right, right),
      stroke: 0.4pt + luma(180),
      fill: (_, r) => if r == 0 { rgb("#1a365d") } else if calc.odd(r) { rgb("#f7fafc") } else { white },
      table.header(
        text(fill: white, weight: "bold")[Classe],
        text(fill: white, weight: "bold")[E4 Val],
        text(fill: white, weight: "bold")[E4 Rob],
        text(fill: white, weight: "bold")[E0 Rob],
        text(fill: white, weight: "bold")[Ganho],
      ),
      [`ADI`], [0,9741], [0,6830], [0,5730], [+0,1100],
      [`BACK`], [0,9820], [0,7550], [0,5025], [+0,2525],
      [`DEB`], [0,9240], [0,8678], [0,5556], [+0,3122],
      [`LYM`], [0,9741], [0,9577], [0,7284], [+0,2293],
      [`MUC`], [0,8911], [0,7812], [0,5011], [+0,2802],
      [`MUS`], [0,9271], [0,8664], [0,5909], [+0,2755],
      [`NORM`], [0,8884], [0,7799], [0,5303], [+0,2496],
      [`STR`], [0,8780], [0,7904], [0,5566], [+0,2338],
      [`TUM`], [0,8941], [0,8291], [0,5445], [+0,2846],
    ),
    caption: [F1 por classe (`E4` vs. `E0`). Todas as 9 classes ganham robustez substancial com `E4`.],
  ),
  figure(
    image("../outputs/figures/cm_robustness_proposal.png", width: 92%),
    caption: [Matriz de confusão normalizada de `E4` em `robustness.csv`. Principal erro residual: `ADI` $->$ `BACK` (43%).],
  ),
)

A análise da matriz de confusão (Figura 6) e dos *423 erros totais* de `E4` em robustez (confiança média nos erros de `0,710`; 135 erros com confiança $>= 80\%$ e 58 acima de $90\%$) revela *três mecanismos claros de falha*:
1. *`ADI` confundido com `BACK` (43% dos tiles de `ADI`):* é o maior erro residual do sistema. Como visto na EDA, `ADI` já possui em média 84,9% de fundo branco; sob `brightness_contrast` (`+0,15` brilho, `1,20×` contraste), suas membranas lipídicas delgadas sofrem saturação próxima a 255, elevando `white_ratio` acima de 85% e fazendo o tile escapar da normalização e parecer vidro vazio (`BACK`).
2. *`TUM` confundido com `NORM` (15%) e `NORM` com `MUC` (9%):* ambos são epitélios glandulares de cólon; sob `gaussian_blur`, a perda de nitidez cromatínica aproxima o padrão textural (LBP) de glândulas tumorais ao da mucosa normal (que contém células caliciformes produtoras de muco, explicando o erro `NORM` $->$ `MUC` na Figura 7).
3. *`MUS` confundido com `STR` (11%):* músculo liso e estroma compartilham coloração fortemente eosinofílica (rosa) e textura fibrosa alongada; sob compressão JPEG (`quality=35`), a perda de microtextura direcional dificulta separá-los por LBP local (Figura 7).

#grid(
  columns: (1.2fr, 0.95fr),
  gutter: 8pt,
  figure(
    image("../outputs/figures/gallery_success_and_errors_robustness.png", width: 100%),
    caption: [Galeria de *acertos* (topo, 100% conf.) e *falhas* de alta confiança (base) de `E4` em `robustness.csv`.],
  ),
  figure(
    image("../outputs/figures/robustness_visual_comparison.png", width: 92%),
    caption: [Casos recuperados nas 4 perturbações (`TUM`, `MUS`, `LYM`, `DEB`): `E0` falha em todos; `E4` recupera todos.],
  ),
)

= Limitações, Mudança de Domínio e Aspectos Éticos/Clínicos

- *Validação por tile vs. paciente:* sem ID de paciente no dataset público, o desempenho pode estar superestimado em relação a pacientes inéditos (potencial correlação entre tiles da mesma lâmina).
- *Perturbações sintéticas vs. mundo real:* as 4 perturbações simulam degradações importantes, mas não esgotam variações reais entre laboratórios (cortes dobrados, artefatos de caneta, corantes H&E extremos ou mudanças de ampliação).
- *Sensibilidade residual em `ADI`:* o limiar fixo `white_ratio >= 0,85` protegeu perfeitamente `BACK` (recall `0,98`), mas prejudicou `ADI` sob clareamento extremo. Como trabalho futuro, um limiar combinado com saturação/gradiente de borda (mantendo leitura puramente por pixels) pode separar membranas adiposas de vidro vazio sem vazamento.
- *Ausência de contexto multi-escala (WSI) e uso não-clínico:* descritores clássicos sobre tiles isolados (`224×224`) não capturam arquitetura tecidual macroscópica. Este sistema tem finalidade *estritamente acadêmica/experimental*, não constitui dispositivo médico e não deve ser utilizado para decisões diagnósticas reais sem validação clínica prospectiva e supervisão de patologistas. Todos os dados utilizados são públicos e anonimizados.

= Engenharia Assistida por IA (`AI-Assisted Engineering`)

Ferramentas de IA generativa foram empregadas como apoio de engenharia sob supervisão e validação técnica direta, especificamente em: (i) auditoria estática do repositório da Etapa 1 e identificação do vazamento em `evaluation_results.json` e do bug de `images[0]`/`Hue`; (ii) estruturação da suíte automatizada de testes de cegueira (`test_blind_inference_invariance`) e do mecanismo criptográfico `freeze_record.json`; (iii) refatoração dos scripts de visualização e revisão estrutural deste relatório. *Controles estritos adotados:* nenhuma imagem do dataset ou dado de teste foi enviada a APIs ou serviços externos; todos os treinamentos, inferências, testes e métricas foram executados *100% localmente em CPU*, com validação independente pelo script oficial `evaluate_pathoshift_crc.mjs`, e todas as decisões de modelagem foram congeladas antes da leitura de `robustness.csv`.

= Conclusão

A investigação responde *afirmativamente* à Pergunta de Investigação: em um classificador clássico fixo (`HSV + LBP + Estatísticas + SVM RBF`), a combinação de filtragem bilateral leve com normalização Reinhard *tissue-aware* (`E4`) produziu sinergia super-aditiva em todas as 4 perturbações, elevando o F1-macro em robustez de *0,5648* (`E0`) e *0,6636* (`E1`) para *0,8123* e reduzindo a queda $Delta "F1-macro"$ em *69,3%* (`+0,3705` $->$ `+0,1136`), com inferência CPU-only em *142,5 s* e bundle de *1,62 MiB*. A análise qualitativa demonstrou que o ganho é consistente nas 9 classes (+11 a +31 pp), ao mesmo tempo em que expôs com transparência a fragilidade residual de `ADI` sob clareamento intenso como direção clara de melhoria futura.

#pagebreak()

// =========================================================================
// REFERÊNCIAS (excluídas do limite de 6 páginas conforme enunciado)
// =========================================================================
#heading(numbering: none)[Referências]
#set par(hanging-indent: 1.5em)

- Immerkaer, J. (1996). _Fast noise variance estimation_. Computer Vision and Image Understanding, 64(2), 300–302.
- Kather, J. N.; Halama, N.; Marx, A. (2018). _100,000 histological images of human colorectal cancer and healthy tissue_. Zenodo. https://doi.org/10.5281/zenodo.1214456 (subconjunto oficial `NCT-CRC-HE-100K-NONORM.zip` utilizado no pacote `PathoShift-CRC`).
- Ojala, T.; Pietikäinen, M.; Mäenpää, T. (2002). _Multiresolution gray-scale and rotation invariant texture classification with local binary patterns_. IEEE TPAMI, 24(7), 971–987.
- Reinhard, E.; Adhikhmin, M.; Gooch, B.; Shirley, P. (2001). _Color transfer between images_. IEEE Computer Graphics and Applications, 21(5), 34–41.
- Tomasi, C.; Manduchi, R. (1998). _Bilateral filtering for gray and color images_. Proceedings of the 6th IEEE International Conference on Computer Vision (ICCV), 839–846.
- Zuiderveld, K. (1994). _Contrast limited adaptive histogram equalization_. Graphics Gems IV, Academic Press, 474–485.

#set par(hanging-indent: 0pt)
#v(0.8em)

// =========================================================================
// APÊNDICE TÉCNICO (excluído do limite de 6 páginas conforme enunciado)
// =========================================================================
#heading(numbering: none)[Apêndice Técnico — Reprodutibilidade, Ambiente e Registro de Congelamento]

*A.1 Hardware e Software Executados (CPU-only):*
- Plataforma: `Android-17-aarch64-64bit` (Linux kernel 6.1+, 8 núcleos CPU ARM64, 11,18 GiB RAM, *GPU disponível/usada: Não*).
- Runtime: Python `3.14.8`, Node.js `26.14.0`, `numpy 2.5.5`, `scipy 1.18.1`, `scikit-image 0.26.0`, `scikit-learn 1.9.1`, `Pillow 13.0.0`, `pandas 3.1.2`, `joblib 1.6.0`.
- Seed global fixada: `42` (`PYTHONHASHSEED`, `random`, `numpy`, `SVC`).

*A.2 Registro Criptográfico de Congelamento (`outputs/freeze_record.json`):*
Gerado em `2026-12-04T21:46:54` no commit Git `e900374f` (e commitado em `fdd68f8` antes de qualquer leitura de `robustness.csv`):

#table(
  columns: (auto, auto, auto, auto, auto, auto),
  align: (left, left, left, right, right, right),
  stroke: 0.4pt + luma(180),
  fill: (_, r) => if r == 0 { rgb("#edf2f7") } else { white },
  table.header[*Experimento*][*YAML SHA-256 (12)*][*Bundle SHA-256 (12)*][*Tamanho*][*Val Inf.*][*Rob Inf.*],
  [`e0_baseline_raw`], [`454f170f4de8`], [`0e0cd090bf3c`], [1,63 MiB], [88,5 s], [97,9 s],
  [`e1_etapa1_reinhard_naive`], [`6caa7dcfeae3`], [`e48e56f9b70b`], [1,77 MiB], [145,9 s], [151,2 s],
  [`e2_ablation_reinhard_tissue`], [`5a7cbb408add`], [`7348a49eb78c`], [1,79 MiB], [132,5 s], [129,3 s],
  [`e3_ablation_bilateral`], [`f8a5fab8905b`], [`dcab9698f851`], [1,38 MiB], [97,9 s], [106,9 s],
  [`e4_proposal_full`], [`fd6924fd7166`], [`2253de5dc1b5`], [1,62 MiB], [139,1 s], [142,5 s],
  [`e4q_proposal_quality`], [`463eca8475d2`], [`3ccad7bd0c1e`], [1,63 MiB], [162,7 s], [160,6 s],
  [`e5_ablation_clahe_lab`], [`dcdd1c792aca`], [`90c9cb597f35`], [1,64 MiB], [207,5 s], [205,5 s],
)

*A.3 Comandos Exatos para Reprodução (Inferência e Avaliação Oficial):*
```bash
# 1. Instalar dependências e pacote local
pip install -r requirements.txt && pip install -e .

# 2. Auditoria somente leitura do pacote oficial e testes anti-vazamento/cegueira
python -m pathoshift verify --dataset-dir ./data/pathoshift-crc
python tests/test_pipeline.py

# 3. Reproduzir inferência 100% cega da proposta congelada (CPU-only, ~2,3 min/manifesto)
python -m pathoshift infer --bundle ./models/e4_proposal_full.joblib \
  --manifest ./data/pathoshift-crc/manifests/validation.csv \
  --dataset-dir ./data/pathoshift-crc --output ./outputs/predictions_validation.csv
python -m pathoshift infer --bundle ./models/e4_proposal_full.joblib \
  --manifest ./data/pathoshift-crc/manifests/robustness.csv \
  --dataset-dir ./data/pathoshift-crc --output ./outputs/predictions_robustness.csv --robustness

# 4. Validar métricas com o avaliador oficial da disciplina
node ./data/pathoshift-crc/evaluate_pathoshift_crc.mjs \
  --manifest ./data/pathoshift-crc/manifests/validation.csv \
  --predictions ./outputs/predictions_validation.csv --output ./outputs/official_metrics_validation.json
node ./data/pathoshift-crc/evaluate_pathoshift_crc.mjs \
  --manifest ./data/pathoshift-crc/manifests/robustness.csv \
  --predictions ./outputs/predictions_robustness.csv --output ./outputs/official_metrics_robustness.json
```
