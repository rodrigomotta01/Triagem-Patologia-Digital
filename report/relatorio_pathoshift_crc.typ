// Relatório Técnico — PathoShift Mini Challenge (PathoShift-CRC, 2026/2)
#set document(
  title: "PathoShift-CRC: Normalização Cromática Tissue-Aware e Filtragem Bilateral para Robustez em Histopatologia Digital",
  author: ("Rodrigo Motta", "Giovane Santos de Lima Bahia", "Yago Amaral Souza"),
)
#set page(
  paper: "a4",
  margin: (top: 1.75cm, bottom: 1.75cm, left: 1.8cm, right: 1.8cm),
  numbering: "1 / 1",
  footer: context [
    #set text(size: 8.5pt, fill: luma(35), weight: "medium")
    PathoShift Mini Challenge (`PathoShift-CRC`) — Processamento de Imagens 2026/2 (UFRRJ)
    #h(1fr)
    Página #counter(page).display("1 / 1", both: true)
  ],
)
#set text(lang: "pt", size: 9.2pt, font: "New Computer Modern")
#set par(justify: true, leading: 0.6em, spacing: 0.7em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => {
  v(0.6em)
  text(size: 11pt, weight: "bold", fill: rgb("#1a365d"), it)
  v(0.2em)
}
#show heading.where(level: 2): it => {
  v(0.4em)
  text(size: 9.6pt, weight: "bold", fill: rgb("#2b6cb0"), it)
  v(0.15em)
}
#show figure.caption: it => text(size: 7.9pt, fill: luma(65), it)
#show table: set text(size: 8pt)

// Cabeçalho limpo e amigável
#align(center)[
  #text(size: 13pt, weight: "bold", fill: rgb("#1a365d"))[
    Normalização de Cor #emph[Tissue-Aware] e Filtragem Bilateral para Robustez em Classificação Histopatológica (`PathoShift-CRC`)
  ]
  #v(0.4em)
  #text(size: 9.2pt)[
    *Rodrigo Motta · Giovane Santos de Lima Bahia · Yago Amaral Souza* \
    #text(size: 8.2pt, fill: luma(75))[Processamento de Imagens (2026/2) — Universidade Federal Rural do Rio de Janeiro (UFRRJ)] \
    #text(size: 7.8pt, fill: luma(90))[Base aproveitada da Etapa 1: `Triagem-Patologia-Digital` (branch `v2-pathoshift-crc`) · 100% CPU-only · Seed: `42`]
  ]
]
#line(length: 100%, stroke: 0.6pt + rgb("#2b6cb0"))
#v(0.35em)

#rect(fill: rgb("#edf2f7"), stroke: (left: 3pt + rgb("#2b6cb0")), inset: 8pt, radius: 3pt, width: 100%)[
  *Resumo.* Na patologia digital, pequenas mudanças de brilho, coloração, desfoque, ruído ou compressão JPEG derrubam drasticamente o desempenho de classificadores treinados apenas em imagens limpas. Neste trabalho, evoluímos nosso pipeline clássico da Etapa 1 para o pacote oficial `PathoShift-CRC` (9 classes de tecido, 11.250 imagens `224×224`) e investigamos se um pré-processamento interpretável de imagens reduz essa queda de desempenho mantendo o classificador fixo (`HSV + LBP + Estatísticas + SVM`). Em experimentos controlados e congelados antes de qualquer acesso ao conjunto de robustez, nossa proposta (`E4`: filtro bilateral leve combinado com normalização de cor Reinhard que protege fundo branco) elevou o F1-macro sob perturbações de *0,5648* (sem pré-processamento) e *0,6636* (Reinhard simples da Etapa 1) para *0,8123* — um ganho de *+24,75 pontos percentuais*, reduzindo a queda de desempenho em *69,3%*, rodando em apenas *142,5 segundos* em CPU comum e ocupando *1,62 MiB*.
]

= Objetivo e Pergunta de Investigação

Na patologia digital, imagens microscópicas (#emph[tiles]) coradas com hematoxilina e eosina (H&E) apresentam ampla variabilidade entre laboratórios e equipamentos de digitalização, com alterações de cor, iluminação, foco, ruído e compressão que comprometem a estabilidade de classificadores treinados apenas em amostras limpas.

Conforme proposto pelo #emph[PathoShift Mini Challenge] (`PathoShift-CRC`), o *objetivo geral* deste trabalho é implementar e avaliar, de maneira reproduzível e estritamente experimental (sem finalidade de diagnóstico clínico), um pipeline completo de Processamento Digital de Imagens (PDI) e classificação sobre recortes histopatológicos individuais (`224×224`). Partindo de um classificador baseline clássico reproduzível, investigamos se escolhas fundamentadas de pré-processamento aumentam a robustez da solução frente a degradações controladas, respondendo à seguinte *Pergunta de Investigação*:

#quote(block: true)[
  *"Mantendo um classificador clássico fixo (`HSV + LBP + Estatísticas + SVM RBF`), combinar um filtro bilateral leve com a normalização de cor Reinhard com proteção de fundo (`tissue-aware`) reduz a queda de F1-macro sob perturbações de brilho/contraste, ruído, desfoque e JPEG em comparação ao modelo sem pré-processamento (`E0`) e ao Reinhard simples da Etapa 1 (`E1`)?"*
]

Para garantir uma comparação justa, mantivemos o extrator de características (129 números por imagem) e o classificador SVM exatamente iguais em todos os testes, variando *somente* a etapa de pré-processamento da imagem.

= Dados, Partições e Análise Exploratória (EDA)

O pacote oficial `PathoShift-CRC` reúne *11.250 recortes (tiles)* no formato TIFF RGB (`224×224` pixels), extraídos sem normalização prévia do conjunto público `NCT-CRC-HE-100K-NONORM` (Kather et al., 2018), distribuídos igualmente em *9 classes*: `ADI` (tecido adiposo), `BACK` (fundo de vidro vazio), `DEB` (debris/necrose), `LYM` (linfócitos), `MUC` (muco), `MUS` (músculo liso), `NORM` (mucosa normal), `STR` (estroma) e `TUM` (tecido tumoral).

Nossa auditoria automática (somente leitura) confirmou a integridade de todos os arquivos:
- *Treino (`train.csv`):* 9.000 imagens (1.000 por classe), usadas com exclusividade para ajustar o normalizador de cor e treinar o classificador;
- *Validação (`validation.csv`):* 2.250 imagens limpas (250 por classe), sem nenhuma imagem repetida do treino, usadas para comparar e congelar as configurações;
- *Robustez (`robustness.csv`):* 2.250 casos gerados em memória sobre as mesmas imagens da validação (nenhuma do treino), divididos equilibradamente em quatro defeitos realistas: alteração de brilho/contraste (563 imagens), compressão JPEG forte com qualidade 35 (563), desfoque gaussiano (562) e ruído gaussiano (562), cada um com sua *seed* fixa;
- *Integridade visual:* todas as 11.250 imagens possuem tamanho exato `224×224` e nenhum arquivo corrompido.

Para evitar qualquer vazamento, a Análise Exploratória (EDA) foi feita *somente sobre o conjunto de treino* (amostra balanceada de 150 imagens por classe). As Figuras 1 e 2 mostram uma descoberta decisiva para o projeto: o fundo vazio (`BACK`) tem em média *96,8%* de pixels quase brancos e quase nenhuma textura (nitidez mediana de *4,2*), e o tecido adiposo (`ADI`) tem *84,9%* de área branca devido aos grandes vacúolos de gordura. Já todas as 7 classes de tecido denso ficam abaixo de *22%* de área branca e apresentam alta nitidez (destaque para `TUM`, com mediana *1.280*, devido ao grande número de núcleos celulares).

#grid(
  columns: (1.05fr, 1.35fr),
  gutter: 8pt,
  figure(
    image("../outputs/figures/eda_classes_mosaic.png", width: 100%),
    caption: [Exemplos das 9 classes no conjunto de treino (`224×224`), indicando fração de fundo branco e nitidez.],
  ),
  figure(
    image("../outputs/figures/eda_quality_by_class.png", width: 100%),
    caption: [Proporção média de pixels claros e nitidez por classe (`train.csv`). O corte de 85% separa `BACK`/`ADI` dos demais tecidos.],
  ),
)

*Limitação importante da divisão dos dados:* o conjunto de origem não informa de qual paciente cada recorte foi retirado. Por isso, a divisão entre treino e validação ocorre *por recorte (tile)*, e não por paciente. Os resultados medem desempenho experimental neste benchmark e não equivalem a uma validação clínica em novos hospitais.

= Aproveitamento da Etapa 1 e Melhorias Realizadas

Aproveitamos integralmente a estrutura modular da Etapa 1. Ao revisar o código anterior, realizamos *seis evoluções e correções principais*:
1. *Substituição do dataset provisório (#emph[placeholder]) pelo pacote oficial:* na Etapa 1, como o pacote oficial ainda não estava disponível, o pipeline utilizou como substituto provisório o dataset #emph[Kather Colorectal Histology] (2016), com 5.000 imagens `150×150` em 8 classes e sem partição de robustez. Nesta entrega, migramos integralmente para o conjunto oficial `PathoShift-CRC` (11.250 imagens `224×224` em 9 classes), seguindo os manifestos oficiais de treino, validação e robustez e o script avaliador da disciplina.
2. *De um único algoritmo de PDI para múltiplas técnicas com ablação:* na Etapa 1, o pré-processamento executava apenas um único algoritmo (a normalização de cor Reinhard simples), sem filtragem espacial nem comparação sob perturbações. Agora, expandimos o pipeline para implementar e comparar múltiplas operações de PDI — filtro bilateral preservador de bordas, Reinhard #emph[tissue-aware] e CLAHE — em sete experimentos controlados (`E0`–`E5`), mantendo o extrator e o SVM fixos para isolar o ganho real de cada técnica.
3. *Referência inadequada na normalização de cor:* o método antigo ajustava a cor padrão usando apenas a *primeira imagem* do treino (`images[0]`). Como a lista vem em ordem alfabética, essa primeira imagem pertence à classe `ADI` (quase toda branca!). Como resultado, o Reinhard antigo (`E1`) desbotava tecidos densos (`TUM`, `LYM`) e criava ruído colorido sobre o vidro vazio (`BACK`), como mostra a Figura 3.
4. *Desperdício no histograma de matiz (Hue):* o código antigo dividia o canal de cor Hue até 256 quando o intervalo útil terminava em 180, deixando cerca de 30% das faixas sempre zeradas. Passamos a usar a escala normalizada completa de 0 a 1.
5. *Uso eficiente de memória e confiança coerente:* a leitura passou a ser feita em fluxo contínuo (*streaming*, abaixo de 400 MB de RAM), e a classe prevista passa a ser sempre a de maior probabilidade calibrada do SVM, evitando divergências entre rótulo e confiança.
6. *Portabilidade sem GPU nem interface gráfica:* todas as operações de imagem usam apenas `NumPy`, `SciPy`, `scikit-image` e `Pillow`, rodando de forma idêntica em Windows, Linux e ARM64.

= Metodologia de Pré-processamento e Protocolo Experimental

== Proposta de Pré-processamento (`E4`)
Nossa proposta principal — definida *antes* de qualquer teste — combina duas operações clássicas, simples e complementares, aplicadas sempre na mesma ordem sobre os pixels RGB da imagem:
1. *Filtro Bilateral Leve (limpeza espacial):* reduz o ruído granulado e suaviza os blocos da compressão JPEG usando uma janela compacta (`5×5`). Diferente de um desfoque comum, o filtro bilateral mistura apenas pixels com cores parecidas, mantendo nítidas as bordas dos núcleos celulares. Ele é aplicado *antes* da correção de cor para que o ruído não atrapalhe o cálculo das estatísticas cromáticas.
2. *Normalização de Cor Reinhard `tissue-aware` (padronização de cor):* converte a imagem para o espaço de cor CIELAB (que separa luminosidade das tonalidades de cor) e traz sua coloração para um padrão de referência aprendido *somente no treino*:
   - *Referência robusta:* em vez de usar uma única foto, sorteamos 200 imagens do treino (`seed=42`), ignoramos automaticamente imagens quase todas brancas (mais de 85% de pixels claros, checando *apenas os pixels*) e tiramos a *mediana* de brilho e cor;
   - *Proteção de fundo e limite de ganho:* se uma imagem nova tiver 85% ou mais de pixels claros, ela é mantida intacta para não pintar vidro vazio de roxo. Nas demais, o ajuste de contraste é limitado ao intervalo de `0,5×` a `2,0×`, evitando amplificar ruído em áreas lisas.

#figure(
  image("../outputs/figures/pdi_before_after_comparison.png", width: 80%),
  caption: [Comparação visual no conjunto de treino: o Reinhard simples da Etapa 1 (`E1`) distorce o fundo branco (`BACK`) e desbota `TUM` e `LYM` por usar uma imagem de gordura como referência; já a proposta (`E4`) mantém `BACK` limpo e padroniza os tecidos preservando os núcleos.],
)

== Extrator Fixo, Classificador e Experimentos de Ablação
Em todos os experimentos mantivemos exatamente a mesma extração de *129 características* por imagem: histograma de cores HSV (96 valores), textura local por *Local Binary Pattern* uniforme (26 valores), média e desvio padrão dos canais RGB (6 valores) e entropia de intensidade (1 valor). Em seguida, aplicamos padronização de escala (`StandardScaler`) e um classificador `SVM` com kernel RBF (`C=1,0`, pesos balanceados e `seed=42`).

Para provar o papel de cada peça, comparamos sete configurações controladas:
- *`E0` (Baseline puro):* imagem crua, sem nenhum pré-processamento;
- *`E1` (Baseline da Etapa 1):* Reinhard simples ajustado na primeira imagem do treino, sem proteção de fundo;
- *`E2` (Ablação A):* apenas a nova normalização Reinhard `tissue-aware`;
- *`E3` (Ablação B):* apenas o filtro bilateral leve;
- *`E4` (Proposta principal, A + B):* filtro bilateral seguido de Reinhard `tissue-aware`;
- *`E4q` (Teste extra de features):* igual à `E4`, adicionando 2 medidas numéricas de qualidade (fração branca e nitidez);
- *`E5` (Teste extra de cor):* filtro bilateral combinado com equalização local adaptativa (CLAHE) no canal de brilho.

== Cuidados Contra Vazamento e Garantia de Leitura Cega
Cinco travas de segurança foram programadas no código e validadas por 10 testes automáticos (`tests/test_pipeline.py`): (1) a pasta do dataset é acessada *somente em modo leitura*; (2) o treino bloqueia automaticamente qualquer arquivo que não seja `train.csv`; (3) *leitura 100% cega*: na inferência, a coluna de rótulo (`label`) é descartada na entrada e todas as funções recebem *apenas a matriz de pixels* — nunca o nome do arquivo, a pasta ou o identificador. Um teste automático (`test_blind_inference_invariance`) copia imagens para uma pasta anônima (`anon_0000.tif`), remove a coluna de rótulos, troca os IDs e embaralha a ordem, comprovando predições *exatamente idênticas*; (4) *congelamento verificável*: rodamos a comparação apenas na validação e salvamos em `outputs/freeze_record.json` as assinaturas digitais (SHA-256) de todos os arquivos de configuração e modelos treinados *antes* de abrir `robustness.csv` — o script final recusa rodar se qualquer arquivo for alterado depois; (5) as informações de perturbação servem apenas para gerar a imagem degradada em memória e são descartadas antes do modelo, que aplica sempre o mesmo processamento para todas as imagens.

Como o enunciado informa os parâmetros das perturbações (ex.: `brightness=0.15;contrast=1.20`, `quality=35`, `sigma=1.2`, `stddev=12`) e as *seeds* sem fixar uma biblioteca única, implementamos versões determinísticas padrão em memória (ajuste linear de contraste e brilho limitado a `0–255`, compressão JPEG via Pillow em RGB, desfoque gaussiano isotrópico e ruído gaussiano aditivo gerado com a *seed* oficial de cada linha).

= Resultados Experimentais, Ablação e Custo Computacional

Embora as partições sejam balanceadas (250 imagens/classe), adotamos *F1-macro* e *F1 por classe* (além de acurácia e matriz de confusão) como métricas principais porque degradações severas provocam colapsos assimétricos em direção a uma única classe (como `BACK`), nos quais a acurácia global sozinha esconderia perdas graves de sensibilidade em tecidos críticos (`TUM`, `ADI`). Todas as métricas foram calculadas pelo avaliador oficial (`node evaluate_pathoshift_crc.mjs`), resumidas na Tabela 1 e nas Figuras 4 e 5.

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right, right, right, right),
    stroke: 0.4pt + luma(180),
    fill: (_, row) => if row == 0 { rgb("#1a365d") } else if row == 5 { rgb("#e6fffa") } else if calc.odd(row) { rgb("#f7fafc") } else { white },
    table.header(
      text(fill: white, weight: "bold")[Experimento],
      text(fill: white, weight: "bold")[Val F1],
      text(fill: white, weight: "bold")[Rob Acc],
      text(fill: white, weight: "bold")[Rob F1],
      text(fill: white, weight: "bold")[Queda F1],
      text(fill: white, weight: "bold")[Brilho],
      text(fill: white, weight: "bold")[Blur],
      text(fill: white, weight: "bold")[Ruído],
      text(fill: white, weight: "bold")[JPEG],
      text(fill: white, weight: "bold")[Tempo],
    ),
    [`E0`: Sem PDI (Baseline)], [0,9353], [0,5573], [0,5648], [0,3705], [0,2459], [0,6338], [0,3597], [0,8539], [97,9 s],
    [`E1`: Reinhard Etapa 1], [0,9188], [0,6644], [0,6636], [0,2552], [0,5839], [0,7526], [0,4779], [0,7831], [151,2 s],
    [`E2`: Reinhard Tissue], [0,9139], [0,6982], [0,6926], [0,2213], [0,6000], [0,7054], [0,5290], [0,8645], [129,3 s],
    [`E3`: Filtro Bilateral], [0,9347], [0,6436], [0,6727], [0,2620], [0,1259], [0,7864], [0,7874], [0,8063], [106,9 s],
    [*`E4`: Proposta (A+B)*], [*0,9259*], [*0,8120*], [*0,8123*], [*0,1136*], [*0,6807*], [*0,8383*], [*0,7979*], [*0,9117*], [*142,5 s*],
    [`E4q`: E4 + Qualidade], [0,9286], [0,8116], [0,8117], [0,1168], [0,6807], [0,8351], [0,7980], [0,9152], [160,6 s],
    [`E5`: Bilateral + CLAHE], [0,9339], [0,8093], [0,8066], [0,1273], [0,7195], [0,7911], [0,7854], [0,8988], [205,5 s],
  ),
  caption: [Desempenho oficial dos 7 experimentos congelados (`evaluate_pathoshift_crc.mjs`). Queda F1 = Val F1 menos Rob F1 (menor é melhor). Tempo = inferência completa das 2.250 imagens de robustez em CPU.],
)

*O que os resultados demonstram claramente:*
- *Fragilidade do baseline (`E0`):* sem pré-processamento, o modelo vai muito bem na validação limpa (`0,9353`), mas despenca para *0,5648* sob perturbações (queda de 39,6%), sofrendo muito em brilho/contraste (`0,2459`) e ruído (`0,3597`).
- *Correção real da Etapa 1 (`E2` vs. `E1`):* apenas trocar o Reinhard antigo pela versão `tissue-aware` já eleva o F1 em robustez de `0,6636` para `0,6926` e corrige a piora que `E1` causava em JPEG (`0,7831` para `0,8645`).
- *Por que combinar os dois funciona tão bem (`E4`):* isoladamente, o Reinhard (`E2`) corrige brilho/contraste (`0,6000`) mas sofre com ruído (`0,5290`), enquanto o bilateral (`E3`) resolve muito bem ruído (`0,7874`) e desfoque (`0,7864`), mas falha em brilho/contraste (`0,1259`). Juntos em `E4`, eles *superam ambas as partes isoladas em todos os 4 tipos de perturbação*, atingindo *0,8123* de F1-macro (*+24,75 pontos percentuais* acima do baseline e *+14,87 pp* acima da Etapa 1) e reduzindo a queda de F1 em *69,3%*, com uma diferença mínima de apenas `0,94 pp` na validação limpa.
- *Comparações extras (`E4q` e `E5`):* adicionar medidas de qualidade (`E4q`) não trouxe ganho em robustez (`0,8117`). O CLAHE (`E5`) se saiu um pouco melhor só em brilho/contraste (`0,7195`), mas perdeu no resultado geral (`0,8066`), em desfoque, ruído e JPEG, além de ser *44% mais lento*.

#grid(
  columns: (1.15fr, 1fr),
  gutter: 8pt,
  figure(
    image("../outputs/figures/ablation_val_vs_robustness.png", width: 100%),
    caption: [F1-macro na validação limpa vs. robustez (esquerda) e queda de desempenho em cada experimento (direita).],
  ),
  figure(
    image("../outputs/figures/robustness_by_perturbation.png", width: 100%),
    caption: [F1-macro separado por tipo de perturbação, destacando a complementaridade entre Bilateral e Reinhard `tissue-aware`.],
  ),
)

*Custo computacional, treinamento e hardware:* todo o trabalho rodou *sem GPU* (CPU ARM64 de 8 núcleos, 11,18 GiB de RAM, `< 400 MB` em *streaming*). O treinamento completo (9.000 imagens) levou *5,9 min* (`355,0 s`, sendo `16,2 s` no SVM) no baseline `E0` e *36,8 min* (`2.206,8 s` sob execução concorrente: `14,5 s` ajuste Reinhard, `35,9 min` extração de features e `38,3 s` ajuste do SVM) na proposta `E4`. A inferência de `E4` levou *139,1 s* na validação e *142,5 s* na robustez (*4× abaixo do limite de 600 s*), com modelo salvo de apenas *1,62 MiB* (`<< 500 MiB`).

= Análise de Erros, Exemplos Visuais e Interpretação Qualitativa

Na avaliação de robustez, nossa proposta `E4` *recuperou 622 imagens* que o baseline `E0` classificava errado, regredindo em apenas 49 (um saldo líquido de *+573 acertos* em 2.250 imagens). Todas as 9 classes tiveram ganho consistente entre *+11,0* e *+31,2 pontos percentuais* (Tabela 2), com destaque para linfócitos (`LYM`: F1 de `0,9577`, queda quase nula), debris (`+31,2 pp`) e tumor (`TUM`: subiu de `0,5445` para `0,8291`).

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
      [`STR`], [0,8780], [0,7904], [0,5567], [+0,2338],
      [`TUM`], [0,8941], [0,8291], [0,5445], [+0,2846],
    ),
    caption: [F1 por classe (`E4` vs. `E0`). Todas as 9 classes evoluíram expressivamente em robustez.],
  ),
  figure(
    image("../outputs/figures/cm_robustness_proposal.png", width: 92%),
    caption: [Matriz de confusão da proposta `E4` em robustez. O principal erro restante é `ADI` previsto como `BACK` (43%).],
  ),
)

Examinando os *423 erros* restantes da proposta `E4` na robustez (entre os quais 135 ocorreram com confiança acima de 80% e 58 acima de 90%), identificamos *três causas visuais bem definidas*:
1. *Gordura (`ADI`) confundida com fundo (`BACK`) em 43% dos casos:* como o tecido adiposo já tem cerca de 85% de área branca, quando a imagem recebe aumento forte de brilho e contraste, suas paredes rosadas muito finas ficam quase totalmente brancas. O recorte passa do limite de 85% de pixels claros e fica muito parecido com vidro vazio (`BACK`, que acertou 98%).
2. *Tumor (`TUM`) confundido com mucosa normal (`NORM`) em 15%, e `NORM` com muco (`MUC`) em 9%:* os dois primeiros são tecidos glandulares muito próximos; quando a imagem está desfocada, a textura dos núcleos fica borrada e o modelo perde o detalhe que separa glândulas normais (ricas em muco) de glândulas tumorais.
3. *Músculo (`MUS`) confundido com estroma (`STR`) em 11%:* ambos têm cor rosa intensa e aspecto fibroso; sob compressão JPEG forte, os blocos apagam a textura fina das fibras musculares (exemplos na Figura 7).

#grid(
  columns: (1.2fr, 0.95fr),
  gutter: 8pt,
  figure(
    image("../outputs/figures/gallery_success_and_errors_robustness.png", width: 100%),
    caption: [Exemplos reais em robustez: *acertos* de alta confiança (linha superior) e *falhas* de alta confiança (linha inferior).],
  ),
  figure(
    image("../outputs/figures/robustness_visual_comparison.png", width: 92%),
    caption: [Quatro casos recuperados (`TUM`, `MUS`, `LYM`, `DEB`): o baseline `E0` erra todos e a proposta `E4` recupera os quatro.],
  ),
)

= Limitações, Mudança de Domínio e Cuidados Éticos e Clínicos

- *Divisão por recorte, não por paciente:* como o conjunto público não identifica os pacientes, recortes de uma mesma lâmina podem aparecer tanto no treino quanto na validação. O resultado deve ser visto como desempenho em benchmark acadêmico, e não como garantia em novos pacientes.
- *Perturbações controladas vs. rotina hospitalar:* as quatro perturbações cobrem falhas comuns, mas laboratórios reais enfrentam ainda dobras no tecido, marcas de caneta, corantes muito distintos e diferentes ampliações ópticas.
- *Sensibilidade restante em `ADI`:* o corte fixo de 85% de área branca protegeu muito bem `BACK`, mas prejudicou `ADI` sob clareamento forte. Como melhoria futura (sem alterar o modelo congelado), combinar área branca com detecção de bordas finas (ainda olhando só os pixels) ajudaria a distinguir gordura de vidro vazio.
- *Uso estritamente acadêmico:* recortes isolados de `224×224` não mostram o contexto global da lâmina inteira. Este software *não é um dispositivo médico* e não pode ser usado para diagnóstico clínico real. Todos os dados empregados são públicos e anonimizados.

= Engenharia Assistida por IA (`AI-Assisted Engineering`)

Ferramentas de inteligência artificial foram utilizadas como apoio técnico ao grupo, sob supervisão e validação direta, nas seguintes atividades: auditoria do código da Etapa 1 (onde foram encontrados os bugs de referência de cor e do canal Hue), estruturação dos testes automatizados de leitura cega e de congelamento por assinatura SHA-256, organização dos gráficos e revisão de clareza deste relatório. *Nenhuma imagem do dataset foi enviada a serviços externos:* todo o treinamento, inferência, testes e validação com o script oficial `evaluate_pathoshift_crc.mjs` foram executados localmente em CPU, com modelos congelados antes do teste de robustez.

= Conclusão

Este trabalho cumpriu integralmente o objetivo geral proposto pelo #emph[PathoShift Mini Challenge]: implementamos e avaliamos, em um protocolo reproduzível, auditável e 100% executável em CPU, um pipeline completo de processamento e classificação de #emph[tiles] histopatológicos individuais no conjunto oficial `PathoShift-CRC`, demonstrando como operações clássicas de PDI mitigam degradações realistas de cor, iluminação, foco, ruído e compressão. Em particular, os experimentos respondem *sim* à nossa Pergunta de Investigação: mantendo o classificador clássico fixo (`HSV + LBP + Estatísticas + SVM RBF`), combinar um filtro bilateral leve com a normalização cromática Reinhard `tissue-aware` (`E4`) produziu ganhos consistentes em *todas as 4 perturbações* e em *todas as 9 classes*, elevando o F1-macro sob perturbações de *0,5648* (`E0`) e *0,6636* (`E1`) para *0,8123* (+24,75 pontos percentuais sobre o baseline) e reduzindo a queda de desempenho em *69,3%*, com inferência em *142,5 s* e modelo compacto de *1,62 MiB*. Por fim, a análise de erros evidenciou a confusão residual entre tecido adiposo clareado (`ADI`) e fundo vazio (`BACK`) como principal oportunidade de aprimoramento futuro, reforçando o escopo estritamente experimental e acadêmico dos resultados.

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
Gerado em `2026-12-04T21:46:54` no commit Git `e900374f` (e registrado no commit `fdd68f8` antes de qualquer leitura de `robustness.csv`):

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
