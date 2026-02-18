import streamlit as st
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px

# Configuração da página
st.set_page_config(
    page_title="Testes de Hipótese - FGV Comunicação",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Introdução aos Testes de Hipótese")
st.markdown("**Disciplina:** Introdução à Ciência de Dados | **Prof.** Matheus C. Pestana")
st.markdown("---")

# Criar abas para cada teste
tab1, tab2, tab3, tab4 = st.tabs(["Teste t", "Qui-Quadrado (χ²)", "ANOVA", "Regressão"])

# ============================================================================
# ABA 1: TESTE T
# ============================================================================
with tab1:
    st.header("🔍 Teste t de Student")
    
    st.markdown("""
    ### O que é o Teste t?
    
    O **Teste t** é usado para comparar médias entre grupos. É como perguntar: 
    "Será que essa diferença que estou vendo é real ou apenas coincidência?"
    
    Imagine que você está comparando a satisfação média de usuários de dois aplicativos diferentes. 
    Você observa que o App A tem média 7.2 e o App B tem média 7.8. Mas será que essa diferença 
    de 0.6 pontos é realmente significativa, ou pode ter acontecido apenas por sorte na amostra?
    
    **Quando usar:**
    - **Teste t de uma amostra:** Comparar a média de um grupo com um valor esperado 
      (ex: "A média de altura dos alunos é realmente 1,70m?")
    - **Teste t de duas amostras:** Comparar médias de dois grupos independentes 
      (ex: "Homens são, em média, mais altos que mulheres?")
    - **Teste t pareado:** Comparar medidas antes e depois no mesmo grupo 
      (ex: "O treinamento melhorou o desempenho dos funcionários?")
    
    ### Como funciona o teste?
    
    O teste t calcula uma **estatística t**, que mede quantos "desvios padrão" separam as duas médias.
    Quanto maior o valor absoluto de t, maior a evidência de que as médias são realmente diferentes.
    
    **Conceitos importantes:**
    
    1. **Hipótese Nula (H0):** "Não há diferença real entre as médias" 
       - Exemplo: μ₁ = μ₂ (as médias populacionais são iguais)
    
    2. **Hipótese Alternativa (H1):** "Existe uma diferença real entre as médias"
       - Exemplo: μ₁ ≠ μ₂ (as médias populacionais são diferentes)
    
    3. **Valor p (p-value):** A probabilidade de observar uma diferença tão grande quanto a encontrada 
       (ou maior) se H0 fosse verdadeira. Em outras palavras: qual a chance disso ser apenas sorte?
       - **Se p < 0,05:** A diferença é **estatisticamente significativa** - rejeitamos H0
       - **Se p ≥ 0,05:** Não há evidência suficiente - não rejeitamos H0
    
    4. **Nível de significância (α):** O limiar que usamos para decidir (geralmente 0,05 ou 5%)
       - Significa que aceitamos 5% de chance de "alarme falso"
    
    ### Por que "Graus de Liberdade" importam?
    
    Os **graus de liberdade (gl)** representam a quantidade de informação independente na sua amostra.
    Para o teste t de duas amostras: **gl = n₁ + n₂ - 2**
    
    - Quanto mais dados você tem, mais graus de liberdade
    - Mais graus de liberdade = distribuição t mais parecida com a normal
    - Com amostras pequenas, precisamos de diferenças maiores para rejeitar H0
    """)
    
    st.markdown("---")
    st.subheader("💡 Simulação Interativa")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Grupo 1**")
        media1 = st.slider("Média do Grupo 1", 0.0, 100.0, 50.0, key="t_media1")
        desvio1 = st.slider("Desvio Padrão do Grupo 1", 1.0, 30.0, 10.0, key="t_desvio1")
        n1 = st.slider("Tamanho do Grupo 1", 10, 100, 30, key="t_n1")
    
    with col2:
        st.markdown("**Grupo 2**")
        media2 = st.slider("Média do Grupo 2", 0.0, 100.0, 55.0, key="t_media2")
        desvio2 = st.slider("Desvio Padrão do Grupo 2", 1.0, 30.0, 10.0, key="t_desvio2")
        n2 = st.slider("Tamanho do Grupo 2", 10, 100, 30, key="t_n2")
    
    # Gerar dados
    np.random.seed(42)
    grupo1 = np.random.normal(media1, desvio1, n1)
    grupo2 = np.random.normal(media2, desvio2, n2)
    
    # Realizar teste t
    t_stat, p_value = stats.ttest_ind(grupo1, grupo2)
    
    # Criar visualização
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(grupo1, alpha=0.6, label=f'Grupo 1 (média={media1})', bins=20, color='skyblue')
    ax.hist(grupo2, alpha=0.6, label=f'Grupo 2 (média={media2})', bins=20, color='salmon')
    ax.set_xlabel('Valores')
    ax.set_ylabel('Frequência')
    ax.set_title('Distribuição dos Dados')
    ax.legend()
    st.pyplot(fig)
    plt.close()
    
    # Mostrar resultados
    st.markdown("### 📊 Resultados do Teste")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Estatística t", f"{t_stat:.4f}")
    with col2:
        st.metric("Valor p", f"{p_value:.4f}")
    with col3:
        if p_value < 0.05:
            st.success("✅ Significativo (p < 0,05)")
        else:
            st.info("⚪ Não significativo (p ≥ 0,05)")
    
    # Interpretação
    st.markdown("### 🎯 Interpretação")
    if p_value < 0.05:
        st.write(f"""
        Com um valor p de {p_value:.4f}, **rejeitamos a hipótese nula**. 
        Isso significa que há evidência estatística de que as médias dos dois grupos são diferentes.
        A diferença observada (Grupo 1: {np.mean(grupo1):.2f} vs Grupo 2: {np.mean(grupo2):.2f}) 
        provavelmente não é apenas coincidência.
        """)
    else:
        st.write(f"""
        Com um valor p de {p_value:.4f}, **não rejeitamos a hipótese nula**. 
        Isso significa que não há evidência suficiente para dizer que as médias são diferentes.
        A diferença observada (Grupo 1: {np.mean(grupo1):.2f} vs Grupo 2: {np.mean(grupo2):.2f}) 
        pode ter ocorrido por acaso.
        """)
    
    # Tabela t
    with st.expander("📋 Tabela de Distribuição t (para consulta)"):
        gl_t = n1 + n2 - 2
        valor_critico = 2.0 if gl_t > 40 else 2.05
        comparacao = '>' if abs(t_stat) > valor_critico else '≤'
        resultado = 'Significativo!' if abs(t_stat) > valor_critico else 'Não significativo'
        
        st.markdown(f"""
        ### Como usar a Tabela t
        
        A tabela t ajuda a determinar se sua estatística t é grande o suficiente para ser significativa.
        
        **Passo a passo:**
        
        1. **Calcule os graus de liberdade (gl):**
           - Para duas amostras independentes: gl = n₁ + n₂ - 2
           - No exemplo acima: gl = {n1} + {n2} - 2 = **{gl_t}**
        
        2. **Escolha o nível de significância (α):**
           - α = 0,05 é o mais comum (5% de chance de erro)
           - α = 0,01 é mais rigoroso (1% de chance de erro)
           - α = 0,10 é mais permissivo (10% de chance de erro)
        
        3. **Encontre o valor crítico na tabela:**
           - Localize a linha com seus graus de liberdade
           - Olhe a coluna do α escolhido
           - Este é o valor crítico
        
        4. **Compare:**
           - Se |t calculado| > valor crítico → **Rejeite H0** (significativo!)
           - Se |t calculado| ≤ valor crítico → **Não rejeite H0** (não significativo)
        
        **No nosso exemplo:**
        - t calculado = {t_stat:.4f}
        - Para gl ≈ {gl_t} e α = 0,05, o valor crítico é aproximadamente {valor_critico:.3f}
        - |{t_stat:.4f}| {comparacao} {valor_critico:.3f} → {resultado}
        
        ---
        
        **Tabela de Valores Críticos da Distribuição t (teste bicaudal)**
        """)
        
        df_t = pd.DataFrame({
            'gl': [10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120, '∞'],
            'α=0.10': [1.812, 1.753, 1.725, 1.708, 1.697, 1.684, 1.676, 1.671, 1.664, 1.660, 1.658, 1.645],
            'α=0.05': [2.228, 2.131, 2.086, 2.060, 2.042, 2.021, 2.009, 2.000, 1.990, 1.984, 1.980, 1.960],
            'α=0.01': [3.169, 2.947, 2.845, 2.787, 2.750, 2.704, 2.678, 2.660, 2.639, 2.626, 2.617, 2.576]
        })
        st.dataframe(df_t, width='stretch')
        
        st.info("""
        💡 **Dica:** Com amostras grandes (gl > 100), a distribuição t se aproxima da distribuição normal (z).
        Por isso, os valores críticos convergem para os valores z (1.645, 1.960, 2.576).
        """)

# ============================================================================
# ABA 2: QUI-QUADRADO
# ============================================================================
with tab2:
    st.header("🔍 Teste Qui-Quadrado (χ²)")
    
    st.markdown("""
    ### O que é o Teste Qui-Quadrado?
    
    O **Teste Qui-Quadrado** é usado para verificar se há relação (associação) entre duas variáveis categóricas.
    É como perguntar: "Será que essas duas características estão conectadas ou são independentes?"
    
    **Exemplo prático:** Você quer saber se há relação entre gênero e preferência política. 
    Se homens e mulheres votassem da mesma forma (proporcionalmente), as variáveis seriam independentes.
    Mas se homens tendem a votar diferente de mulheres, há uma associação.
    
    ### Quando usar o Qui-Quadrado?
    
    - **Teste de independência:** Verificar se duas variáveis categóricas estão relacionadas
      - Ex: Há relação entre nível educacional e opinião sobre política ambiental?
      
    - **Teste de homogeneidade:** Verificar se diferentes grupos têm a mesma distribuição
      - Ex: As três lojas têm a mesma distribuição de vendas por categoria de produto?
      
    - **Teste de aderência:** Verificar se os dados seguem uma distribuição esperada
      - Ex: O dado está equilibrado? (esperamos 1/6 para cada face)
    
    ### Como funciona o teste?
    
    O qui-quadrado compara as **frequências observadas** (o que você realmente mediu) com as 
    **frequências esperadas** (o que você esperaria se não houvesse relação).
    
    **Fórmula:** χ² = Σ [(Observado - Esperado)² / Esperado]
    
    - Quanto maior o χ², maior a diferença entre observado e esperado
    - Quanto maior a diferença, mais evidência de associação
    
    **Conceitos importantes:**
    
    1. **Hipótese Nula (H0):** "As variáveis são independentes" 
       - Não há relação entre gênero e preferência política
    
    2. **Hipótese Alternativa (H1):** "As variáveis estão associadas"
       - Existe uma relação entre gênero e preferência política
    
    3. **Valor p:** A probabilidade de observar uma associação tão forte quanto a encontrada 
       se as variáveis fossem realmente independentes
       - **Se p < 0,05:** Há associação significativa - rejeitamos H0
       - **Se p ≥ 0,05:** Não há evidência de associação - não rejeitamos H0
    
    ### Graus de Liberdade no Qui-Quadrado
    
    Para uma tabela de contingência: **gl = (linhas - 1) × (colunas - 1)**
    
    - Tabela 2×2 (ex: gênero × preferência): gl = (2-1) × (2-1) = **1**
    - Tabela 3×2 (ex: idade × preferência): gl = (3-1) × (2-1) = **2**
    - Tabela 3×4: gl = (3-1) × (4-1) = **6**
    
    Os graus de liberdade representam quantas células da tabela podem variar livremente 
    quando os totais marginais são fixos.
    """)
    
    st.markdown("---")
    st.subheader("💡 Simulação Interativa")
    
    st.markdown("**Exemplo: Relação entre Gênero e Preferência de Produto**")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Homens**")
        h_prod_a = st.slider("Homens preferem Produto A", 0, 100, 40, key="h_a")
        h_prod_b = st.slider("Homens preferem Produto B", 0, 100, 60, key="h_b")
    
    with col2:
        st.markdown("**Mulheres**")
        m_prod_a = st.slider("Mulheres preferem Produto A", 0, 100, 65, key="m_a")
        m_prod_b = st.slider("Mulheres preferem Produto B", 0, 100, 35, key="m_b")
    
    # Criar tabela de contingência
    tabela_observada = np.array([[h_prod_a, h_prod_b], 
                                  [m_prod_a, m_prod_b]])
    
    # Realizar teste qui-quadrado
    chi2, p_value_chi, dof, expected = stats.chi2_contingency(tabela_observada)
    
    # Visualização
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Frequências Observadas**")
        df_obs = pd.DataFrame(tabela_observada, 
                             columns=['Produto A', 'Produto B'],
                             index=['Homens', 'Mulheres'])
        st.dataframe(df_obs, width='stretch')
    
    with col2:
        st.markdown("**Frequências Esperadas (se não houvesse associação)**")
        df_exp = pd.DataFrame(expected, 
                             columns=['Produto A', 'Produto B'],
                             index=['Homens', 'Mulheres'])
        st.dataframe(df_exp.round(2), width='stretch')
    
    # Gráfico
    fig = go.Figure(data=[
        go.Bar(name='Produto A', x=['Homens', 'Mulheres'], y=[h_prod_a, m_prod_a]),
        go.Bar(name='Produto B', x=['Homens', 'Mulheres'], y=[h_prod_b, m_prod_b])
    ])
    fig.update_layout(barmode='group', title='Preferências por Gênero')
    st.plotly_chart(fig, width='stretch')
    
    # Resultados
    st.markdown("### 📊 Resultados do Teste")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Estatística χ²", f"{chi2:.4f}")
    with col2:
        st.metric("Valor p", f"{p_value_chi:.4f}")
    with col3:
        if p_value_chi < 0.05:
            st.success("✅ Significativo (p < 0,05)")
        else:
            st.info("⚪ Não significativo (p ≥ 0,05)")
    
    # Interpretação
    st.markdown("### 🎯 Interpretação")
    if p_value_chi < 0.05:
        st.write(f"""
        Com um valor p de {p_value_chi:.4f}, **rejeitamos a hipótese nula**. 
        Isso significa que há uma associação significativa entre gênero e preferência de produto.
        As escolhas não são independentes do gênero.
        """)
    else:
        st.write(f"""
        Com um valor p de {p_value_chi:.4f}, **não rejeitamos a hipótese nula**. 
        Isso significa que não há evidência de associação entre gênero e preferência de produto.
        As variáveis parecem ser independentes.
        """)
    
    # Tabela qui-quadrado
    with st.expander("📋 Tabela de Distribuição χ² (para consulta)"):
        st.markdown(f"""
        ### Como usar a Tabela χ²
        
        A tabela qui-quadrado ajuda a determinar se o valor χ² calculado é suficientemente grande 
        para indicar associação significativa.
        
        **Passo a passo:**
        
        1. **Calcule os graus de liberdade (gl):**
           - gl = (número de linhas - 1) × (número de colunas - 1)
           - No exemplo acima: gl = (2-1) × (2-1) = **{dof}**
        
        2. **Escolha o nível de significância (α):**
           - α = 0,05 é o padrão (5% de chance de erro)
           - α = 0,01 é mais rigoroso (1% de chance de erro)
           - α = 0,10 é mais permissivo (10% de chance de erro)
        
        3. **Encontre o valor crítico na tabela:**
           - Localize a linha com seus graus de liberdade
           - Olhe a coluna do α escolhido
           - Este é o valor crítico de χ²
        
        4. **Compare:**
           - Se χ² calculado > valor crítico → **Rejeite H0** (há associação!)
           - Se χ² calculado ≤ valor crítico → **Não rejeite H0** (independentes)
        
        **No nosso exemplo:**
        - χ² calculado = {chi2:.4f}
        - Para gl = {dof} e α = 0,05, o valor crítico é {3.841 if dof == 1 else 5.991:.3f}
        - {chi2:.4f} {'>' if chi2 > (3.841 if dof == 1 else 5.991) else '≤'} {3.841 if dof == 1 else 5.991:.3f} → {'Há associação!' if chi2 > (3.841 if dof == 1 else 5.991) else 'Independentes'}
        
        ---
        
        **Tabela de Valores Críticos da Distribuição χ²**
        """)
        
        df_chi = pd.DataFrame({
            'gl': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            'α=0.10': [2.706, 4.605, 6.251, 7.779, 9.236, 10.645, 12.017, 13.362, 14.684, 15.987],
            'α=0.05': [3.841, 5.991, 7.815, 9.488, 11.070, 12.592, 14.067, 15.507, 16.919, 18.307],
            'α=0.01': [6.635, 9.210, 11.345, 13.277, 15.086, 16.812, 18.475, 20.090, 21.666, 23.209]
        })
        st.dataframe(df_chi, width='stretch')
        
        st.info("""
        💡 **Importante:** O teste qui-quadrado só é válido quando:
        - As categorias são mutuamente exclusivas (cada observação só pode estar em uma célula)
        - As frequências esperadas são ≥ 5 em pelo menos 80% das células
        - Para tabelas 2×2, todas as frequências esperadas devem ser ≥ 5
        
        Se essas condições não forem atendidas, considere usar o Teste Exato de Fisher.
        """)

# ============================================================================
# ABA 3: ANOVA
# ============================================================================
with tab3:
    st.header("🔍 ANOVA (Análise de Variância)")
    
    st.markdown("""
    ### O que é ANOVA?
    
    **ANOVA** (Analysis of Variance) é usada para comparar médias de três ou mais grupos simultaneamente.
    É como perguntar: "Será que pelo menos um desses grupos é diferente dos outros?"
    
    **Por que não fazer vários testes t?** 
    Se você tem 4 grupos e faz testes t aos pares (A vs B, A vs C, A vs D, B vs C, B vs D, C vs D), 
    são 6 testes! Isso aumenta muito a chance de encontrar diferenças "falsas" apenas por sorte.
    A ANOVA controla esse problema testando todos os grupos de uma vez.
    
    ### Quando usar ANOVA?
    
    - Comparar **3 ou mais grupos** em uma variável numérica
      - Ex: Satisfação com 4 marcas diferentes de smartphone
      - Ex: Desempenho em teste usando 3 métodos de ensino diferentes
      - Ex: Vendas em 5 regiões geográficas
    
    - **Condições necessárias:**
      - Variável dependente é numérica (contínua)
      - Grupos são independentes
      - Dados aproximadamente normais em cada grupo
      - Variâncias similares entre grupos (homogeneidade)
    
    ### Como funciona a ANOVA?
    
    A ANOVA decompõe a variabilidade total dos dados em duas partes:
    
    1. **Variação ENTRE grupos:** Quanto as médias dos grupos diferem entre si
       - Se os grupos forem realmente diferentes, essa variação será grande
    
    2. **Variação DENTRO dos grupos:** Quanto os valores variam dentro de cada grupo
       - Essa é a variação "natural" ou "ruído"
    
    **Estatística F = Variação ENTRE grupos / Variação DENTRO dos grupos**
    
    - Se F é grande → as diferenças entre grupos são maiores que a variação natural → significativo
    - Se F é pequeno → as diferenças entre grupos são comparáveis ao ruído → não significativo
    
    **Conceitos importantes:**
    
    1. **Hipótese Nula (H0):** "Todas as médias são iguais" 
       - μ₁ = μ₂ = μ₃ = ... = μₖ
    
    2. **Hipótese Alternativa (H1):** "Pelo menos uma média é diferente das outras"
       - Não significa que todas são diferentes, apenas que há pelo menos uma diferença
    
    3. **Valor p:** A probabilidade de observar diferenças tão grandes quanto as encontradas 
       se todos os grupos fossem realmente iguais
       - **Se p < 0,05:** Pelo menos um grupo difere - rejeitamos H0
       - **Se p ≥ 0,05:** Não há evidência de diferença - não rejeitamos H0
    
    ### Graus de Liberdade na ANOVA
    
    A ANOVA trabalha com dois tipos de graus de liberdade:
    
    1. **gl₁ (entre grupos):** número de grupos - 1
       - Representa a liberdade de variação entre as médias dos grupos
    
    2. **gl₂ (dentro dos grupos):** total de observações - número de grupos
       - Representa a liberdade de variação dentro de cada grupo
    
    **Exemplo:** 3 grupos com 50 observações cada (total = 150)
    - gl₁ = 3 - 1 = 2
    - gl₂ = 150 - 3 = 147
    
    ### E se a ANOVA for significativa?
    
    Se rejeitar H0, você sabe que **há diferença**, mas não sabe **onde** está a diferença!
    
    **Próximos passos (testes post-hoc):**
    - Teste de Tukey: compara todos os pares de grupos
    - Teste de Bonferroni: ajusta para múltiplas comparações
    - Teste de Scheffé: mais conservador
    
    Esses testes identificam quais grupos específicos diferem entre si.
    """)
    
    st.markdown("---")
    st.subheader("💡 Simulação Interativa")
    
    st.markdown("**Exemplo: Comparando satisfação com 3 produtos**")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**Produto A**")
        media_a = st.slider("Média Produto A", 0.0, 10.0, 6.0, key="anova_a")
        desvio_a = st.slider("Desvio Padrão A", 0.5, 3.0, 1.5, key="anova_desvio_a")
    
    with col2:
        st.markdown("**Produto B**")
        media_b = st.slider("Média Produto B", 0.0, 10.0, 7.0, key="anova_b")
        desvio_b = st.slider("Desvio Padrão B", 0.5, 3.0, 1.5, key="anova_desvio_b")
    
    with col3:
        st.markdown("**Produto C**")
        media_c = st.slider("Média Produto C", 0.0, 10.0, 7.5, key="anova_c")
        desvio_c = st.slider("Desvio Padrão C", 0.5, 3.0, 1.5, key="anova_desvio_c")
    
    n_per_group = st.slider("Tamanho de cada grupo", 20, 100, 50, key="anova_n")
    
    # Gerar dados
    np.random.seed(42)
    grupo_a = np.random.normal(media_a, desvio_a, n_per_group)
    grupo_b = np.random.normal(media_b, desvio_b, n_per_group)
    grupo_c = np.random.normal(media_c, desvio_c, n_per_group)
    
    # Realizar ANOVA
    f_stat, p_value_anova = stats.f_oneway(grupo_a, grupo_b, grupo_c)
    
    # Visualização
    data_plot = pd.DataFrame({
        'Satisfação': np.concatenate([grupo_a, grupo_b, grupo_c]),
        'Produto': ['A']*n_per_group + ['B']*n_per_group + ['C']*n_per_group
    })
    
    fig, ax = plt.subplots(figsize=(10, 6))
    data_plot.boxplot(column='Satisfação', by='Produto', ax=ax)
    ax.set_title('Distribuição de Satisfação por Produto')
    ax.set_xlabel('Produto')
    ax.set_ylabel('Satisfação (0-10)')
    plt.suptitle('')
    st.pyplot(fig)
    plt.close()
    
    # Estatísticas descritivas
    st.markdown("### 📊 Estatísticas Descritivas")
    desc_stats = pd.DataFrame({
        'Produto': ['A', 'B', 'C'],
        'Média': [np.mean(grupo_a), np.mean(grupo_b), np.mean(grupo_c)],
        'Desvio Padrão': [np.std(grupo_a), np.std(grupo_b), np.std(grupo_c)],
        'N': [n_per_group, n_per_group, n_per_group]
    })
    st.dataframe(desc_stats.round(2), width='stretch')
    
    # Resultados
    st.markdown("### 📊 Resultados da ANOVA")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Estatística F", f"{f_stat:.4f}")
    with col2:
        st.metric("Valor p", f"{p_value_anova:.4f}")
    with col3:
        if p_value_anova < 0.05:
            st.success("✅ Significativo (p < 0,05)")
        else:
            st.info("⚪ Não significativo (p ≥ 0,05)")
    
    # Interpretação
    st.markdown("### 🎯 Interpretação")
    if p_value_anova < 0.05:
        st.write(f"""
        Com um valor p de {p_value_anova:.4f}, **rejeitamos a hipótese nula**. 
        Isso significa que há diferença significativa entre pelo menos dois produtos.
        As médias observadas (A: {np.mean(grupo_a):.2f}, B: {np.mean(grupo_b):.2f}, C: {np.mean(grupo_c):.2f})
        não são todas iguais.
        
        **Próximo passo:** Para saber quais produtos diferem entre si, seria necessário um teste post-hoc 
        (como o teste de Tukey).
        """)
    else:
        st.write(f"""
        Com um valor p de {p_value_anova:.4f}, **não rejeitamos a hipótese nula**. 
        Isso significa que não há evidência de diferença significativa entre os produtos.
        As médias observadas (A: {np.mean(grupo_a):.2f}, B: {np.mean(grupo_b):.2f}, C: {np.mean(grupo_c):.2f})
        são estatisticamente similares.
        """)
    
    # Tabela F
    with st.expander("📋 Tabela de Distribuição F (para consulta)"):
        gl1 = 2  # número de grupos - 1 (3 grupos)
        gl2 = 3 * n_per_group - 3  # total - número de grupos
        
        st.markdown(f"""
        ### Como usar a Tabela F
        
        A tabela F ajuda a determinar se o valor F calculado indica diferença significativa entre os grupos.
        
        **Passo a passo:**
        
        1. **Calcule os graus de liberdade:**
           - **gl₁ (numerador)** = número de grupos - 1
             - No exemplo: 3 grupos - 1 = **{gl1}**
           
           - **gl₂ (denominador)** = total de observações - número de grupos
             - No exemplo: {3 * n_per_group} observações - 3 grupos = **{gl2}**
        
        2. **Escolha o nível de significância (α):**
           - α = 0,05 é o mais comum (5% de chance de erro)
           - α = 0,01 é mais rigoroso (1% de chance de erro)
        
        3. **Encontre o valor crítico na tabela:**
           - Localize a linha que combina gl₁ e gl₂ (ou aproximados)
           - Olhe a coluna do α escolhido
           - Este é o valor crítico de F
        
        4. **Compare:**
           - Se F calculado > valor crítico → **Rejeite H0** (há diferença!)
           - Se F calculado ≤ valor crítico → **Não rejeite H0** (grupos similares)
        
        **No nosso exemplo:**
        - F calculado = {f_stat:.4f}
        - Para gl₁={gl1}, gl₂≈{gl2} e α=0,05, o valor crítico é aproximadamente {3.15 if gl2 > 50 else 3.20:.2f}
        - {f_stat:.4f} {'>' if f_stat > 3.15 else '≤'} {3.15 if gl2 > 50 else 3.20:.2f} → {'Há diferença significativa!' if f_stat > 3.15 else 'Grupos similares'}
        
        ---
        
        **Tabela de Valores Críticos da Distribuição F (α = 0,05)**
        
        A tabela abaixo mostra valores para diferentes combinações de gl₁ (colunas) e gl₂ (linhas).
        """)
        
        df_f = pd.DataFrame({
            'gl₂ \\ gl₁': ['10', '15', '20', '30', '40', '60', '80', '100', '120', '∞'],
            '2': [4.10, 3.68, 3.49, 3.32, 3.23, 3.15, 3.11, 3.09, 3.07, 3.00],
            '3': [3.71, 3.29, 3.10, 2.92, 2.84, 2.76, 2.72, 2.70, 2.68, 2.60],
            '4': [3.48, 3.06, 2.87, 2.69, 2.61, 2.53, 2.49, 2.46, 2.45, 2.37],
            '5': [3.33, 2.90, 2.71, 2.53, 2.45, 2.37, 2.33, 2.31, 2.29, 2.21]
        })
        st.dataframe(df_f, width='stretch')
        
        st.markdown("""
        **Tabela de Valores Críticos da Distribuição F (α = 0,01)**
        """)
        
        df_f_01 = pd.DataFrame({
            'gl₂ \\ gl₁': ['10', '15', '20', '30', '40', '60', '80', '100', '120', '∞'],
            '2': [7.56, 6.36, 5.85, 5.39, 5.18, 4.98, 4.88, 4.82, 4.79, 4.61],
            '3': [6.55, 5.42, 4.94, 4.51, 4.31, 4.13, 4.04, 3.98, 3.95, 3.78],
            '4': [5.99, 4.89, 4.43, 4.02, 3.83, 3.65, 3.56, 3.51, 3.48, 3.32],
            '5': [5.64, 4.56, 4.10, 3.70, 3.51, 3.34, 3.26, 3.21, 3.17, 3.02]
        })
        st.dataframe(df_f_01, width='stretch')
        
        st.info("""
        💡 **Como ler a tabela:**
        - Encontre gl₁ (colunas) = número de grupos - 1
        - Encontre gl₂ (linhas) = total de observações - número de grupos
        - O valor na interseção é o F crítico
        - Se seu F calculado for maior, a diferença entre grupos é significativa!
        
        **Observação:** Com amostras muito grandes (gl₂ → ∞), os valores críticos diminuem, 
        facilitando encontrar significância.
        """)
        

# ============================================================================
# ABA 4: REGRESSÃO
# ============================================================================
with tab4:
    st.header("🔍 Regressão Linear (como Teste de Hipótese)")
    
    st.markdown("""
    ### O que é Regressão Linear?
    
    A **Regressão Linear** examina se uma variável pode prever outra, e quão forte é essa relação.
    É como perguntar: "Será que X realmente influencia Y? E quanto?"
    
    **Diferença dos outros testes:**
    - Teste t, ANOVA, χ²: comparam grupos ou categorias
    - Regressão: examina relação contínua entre duas variáveis numéricas
    
    ### Quando usar Regressão Linear?
    
    - Verificar se há relação linear entre duas variáveis numéricas
      - Ex: "Horas de estudo predizem a nota no exame?"
      - Ex: "Temperatura afeta vendas de sorvete?"
      - Ex: "Investimento em marketing aumenta vendas?"
    
    - Quantificar a força dessa relação
    - Fazer previsões baseadas em uma variável
    
    **Condições necessárias:**
    - Relação aproximadamente linear entre X e Y
    - Resíduos (erros) com distribuição normal
    - Variância constante dos resíduos (homocedasticidade)
    - Observações independentes
    
    ### Como funciona a Regressão?
    
    A regressão linear encontra a "melhor linha reta" que descreve a relação entre X e Y.
    
    **Equação da linha:** Y = β₀ + β₁X + ε
    
    - **β₀ (intercepto):** valor de Y quando X = 0
    - **β₁ (coeficiente/inclinação):** quanto Y muda quando X aumenta 1 unidade
    - **ε (erro):** variação não explicada pela relação linear
    
    **Exemplo:** Nota = 5.0 + 0.8 × Horas de Estudo
    - Intercepto = 5.0: nota base sem estudar
    - Coeficiente = 0.8: cada hora de estudo aumenta 0.8 pontos na nota
    
    ### Medidas importantes na Regressão
    
    1. **Coeficiente (β₁):**
       - Positivo: quando X aumenta, Y também aumenta
       - Negativo: quando X aumenta, Y diminui
       - Próximo de zero: X não afeta Y
    
    2. **Valor p do coeficiente:**
       - Testa: H0: β₁ = 0 (X não tem efeito em Y)
       - Se p < 0,05: X realmente prediz Y (relação significativa)
       - Se p ≥ 0,05: não há evidência de que X prediz Y
    
    3. **R² (coeficiente de determinação):**
       - Varia de 0 a 1 (ou 0% a 100%)
       - Indica quanto da variação em Y é explicada por X
       - **R² = 0,70** → 70% da variação em Y é explicada por X
       - **R² = 0,30** → apenas 30% é explicada; outros fatores importam
       - **R² = 0,90** → 90% explicado; X é um ótimo preditor!
    
    **Interpretação do R²:**
    - R² ≥ 0,70: relação forte
    - 0,40 ≤ R² < 0,70: relação moderada
    - R² < 0,40: relação fraca
    
    4. **Correlação (r):**
       - É a raiz quadrada de R² (com o sinal do coeficiente)
       - Varia de -1 a +1
       - r próximo de +1: forte relação positiva
       - r próximo de -1: forte relação negativa
       - r próximo de 0: sem relação linear
    
    ### Conceitos importantes:
    
    1. **Hipótese Nula (H0):** "Não há relação linear entre X e Y" 
       - O coeficiente β₁ = 0
    
    2. **Hipótese Alternativa (H1):** "Existe relação linear entre X e Y"
       - O coeficiente β₁ ≠ 0
    
    3. **Correlação ≠ Causação:**
       - Mesmo que haja relação forte, X não necessariamente **causa** Y
       - Ex: venda de sorvete e afogamentos estão correlacionados (ambos aumentam no verão),
         mas sorvete não causa afogamentos!
    
    ### Erro Padrão e Graus de Liberdade
    
    - **Erro padrão do coeficiente:** mede a incerteza da estimativa
      - Quanto menor, mais precisa é nossa estimativa
    
    - **Graus de liberdade:** n - 2 (total de observações - 2 parâmetros estimados)
      - Com mais dados, estimativas mais precisas
    
    ### Resíduos: Verificando o ajuste
    
    **Resíduos** = valores observados - valores previstos
    
    Se o modelo for bom:
    - Resíduos distribuídos aleatoriamente em torno de zero
    - Sem padrão sistemático nos resíduos
    - Variância constante ao longo de X
    
    Se há padrão nos resíduos → talvez a relação não seja linear!
    """)
    
    st.markdown("---")
    st.subheader("💡 Simulação Interativa")
    
    st.markdown("**Exemplo: Relação entre Horas de Estudo e Nota Final**")
    
    col1, col2 = st.columns(2)
    
    with col1:
        coef = st.slider("Força da relação (coeficiente)", -2.0, 2.0, 0.8, 0.1, key="reg_coef")
        intercept = st.slider("Nota base (intercepto)", 0.0, 10.0, 5.0, key="reg_int")
    
    with col2:
        noise = st.slider("Variabilidade (ruído)", 0.0, 3.0, 0.5, 0.1, key="reg_noise")
        n_students = st.slider("Número de alunos", 20, 100, 50, key="reg_n")
    
    # Gerar dados
    np.random.seed(42)
    horas_estudo = np.random.uniform(0, 10, n_students)
    nota = intercept + coef * horas_estudo + np.random.normal(0, noise, n_students)
    nota = np.clip(nota, 0, 10)  # Manter notas entre 0 e 10
    
    # Realizar regressão
    slope, intercept_calc, r_value, p_value_reg, std_err = stats.linregress(horas_estudo, nota)
    r_squared = r_value**2
    
    # Visualização
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(horas_estudo, nota, alpha=0.6, s=50, label='Observações')
    
    # Linha de regressão
    x_line = np.array([0, 10])
    y_line = slope * x_line + intercept_calc
    ax.plot(x_line, y_line, 'r-', linewidth=2, label=f'Linha de Regressão (y = {intercept_calc:.2f} + {slope:.2f}x)')
    
    ax.set_xlabel('Horas de Estudo')
    ax.set_ylabel('Nota Final (0-10)')
    ax.set_title('Regressão: Horas de Estudo vs Nota Final')
    ax.legend()
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    plt.close()
    
    # Resultados
    st.markdown("### 📊 Resultados da Regressão")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Coeficiente", f"{slope:.4f}")
    with col2:
        st.metric("R² (ajuste)", f"{r_squared:.4f}")
    with col3:
        st.metric("Valor p", f"{p_value_reg:.4f}")
    with col4:
        if p_value_reg < 0.05:
            st.success("✅ Significativo")
        else:
            st.info("⚪ Não significativo")
    
    # Interpretação
    st.markdown("### 🎯 Interpretação")
    
    st.write(f"""
    **Equação da reta:** Nota = {intercept_calc:.2f} + {slope:.2f} × Horas de Estudo
    
    **O que isso significa:**
    - Cada hora adicional de estudo está associada a um aumento de {slope:.2f} pontos na nota
    - O R² de {r_squared:.4f} indica que {r_squared*100:.1f}% da variação nas notas é explicada pelas horas de estudo
    """)
    
    if p_value_reg < 0.05:
        st.write(f"""
        Com um valor p de {p_value_reg:.4f}, **rejeitamos a hipótese nula**. 
        Isso significa que há uma relação estatisticamente significativa entre horas de estudo e nota final.
        O tempo de estudo é um preditor válido do desempenho.
        """)
    else:
        st.write(f"""
        Com um valor p de {p_value_reg:.4f}, **não rejeitamos a hipótese nula**. 
        Isso significa que não há evidência suficiente de relação linear entre horas de estudo e nota final.
        Outros fatores podem ser mais importantes.
        """)
    
    # Interpretação do R²
    st.markdown("### 📈 Entendendo o R²")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if r_squared >= 0.7:
            st.success(f"**R² = {r_squared:.3f} ({r_squared*100:.1f}%)**")
            st.write("✅ **Ajuste forte!** A variável X explica bem Y.")
        elif r_squared >= 0.4:
            st.warning(f"**R² = {r_squared:.3f} ({r_squared*100:.1f}%)**")
            st.write("⚠️ **Ajuste moderado.** Há alguma relação, mas outros fatores também importam.")
        else:
            st.error(f"**R² = {r_squared:.3f} ({r_squared*100:.1f}%)**")
            st.write("❌ **Ajuste fraco.** X não explica bem Y. Outros fatores são mais importantes.")
    
    with col2:
        st.metric("Correlação (r)", f"{r_value:.3f}")
        if abs(r_value) >= 0.8:
            st.write("Correlação muito forte")
        elif abs(r_value) >= 0.6:
            st.write("Correlação forte")
        elif abs(r_value) >= 0.4:
            st.write("Correlação moderada")
        elif abs(r_value) >= 0.2:
            st.write("Correlação fraca")
        else:
            st.write("Correlação muito fraca ou inexistente")
    
    # Tabela de referência
    with st.expander("📋 Guia de Interpretação da Regressão"):
        st.markdown(f"""
        ### Como interpretar os resultados
        
        **1. Significância estatística (valor p):**
        - Nosso valor p = {p_value_reg:.4f}
        - {"✅ p < 0,05: A relação é estatisticamente significativa" if p_value_reg < 0.05 else "❌ p ≥ 0,05: Não há evidência estatística de relação"}
        - Isso responde: "X realmente prediz Y, ou é só coincidência?"
        
        **2. Força da relação (R²):**
        - Nosso R² = {r_squared:.4f} ({r_squared*100:.1f}%)
        - Isso significa: {r_squared*100:.1f}% da variação em Y é explicada por X
        - Os outros {(1-r_squared)*100:.1f}% são explicados por outros fatores
        
        **3. Direção e magnitude (coeficiente):**
        - Coeficiente = {slope:.4f}
        - {"Positivo: quando X aumenta, Y também aumenta" if slope > 0 else "Negativo: quando X aumenta, Y diminui"}
        - Cada unidade de aumento em X resulta em {abs(slope):.4f} unidades de {"aumento" if slope > 0 else "diminuição"} em Y
        
        ---
        
        ### Tabela de Interpretação do R²
        """)
        
        df_r2 = pd.DataFrame({
            'R²': ['0,00 - 0,19', '0,20 - 0,39', '0,40 - 0,69', '0,70 - 0,89', '0,90 - 1,00'],
            'Interpretação': ['Muito fraco', 'Fraco', 'Moderado', 'Forte', 'Muito forte'],
            'Significado': [
                'X quase não explica Y',
                'X explica pouco de Y',
                'X explica parte de Y',
                'X explica bem Y',
                'X explica quase tudo de Y'
            ]
        })
        st.dataframe(df_r2, width='stretch')
        
        st.markdown("""
        ### Tabela de Interpretação da Correlação (r)
        """)
        
        df_corr = pd.DataFrame({
            'Correlação |r|': ['0,00 - 0,19', '0,20 - 0,39', '0,40 - 0,59', '0,60 - 0,79', '0,80 - 1,00'],
            'Força': ['Muito fraca', 'Fraca', 'Moderada', 'Forte', 'Muito forte']
        })
        st.dataframe(df_corr, width='stretch')
        
        st.info("""
        💡 **Importante lembrar:**
        
        1. **Correlação não implica causação:** Mesmo com R² alto e p-valor baixo, não podemos 
           afirmar que X causa Y. Pode haver outros fatores ou a relação pode ser inversa.
        
        2. **Outliers influenciam muito:** Valores extremos podem distorcer a linha de regressão.
           Sempre visualize seus dados!
        
        3. **Apenas relações lineares:** Regressão linear só detecta relações em linha reta.
           Pode haver relações fortes não-lineares que a regressão linear não captura.
        
        4. **Extrapolação é perigosa:** Não use a equação para prever além do intervalo dos seus dados.
           A relação pode mudar fora desse intervalo.
        """)
        
        st.markdown(f"""
        ### Graus de Liberdade e Erro Padrão
        
        **Graus de liberdade:** {n_students - 2}
        - Calculado como: n - 2 = {n_students} - 2
        - Precisamos "gastar" 2 graus de liberdade para estimar o intercepto e a inclinação
        
        **Erro padrão do coeficiente:** {std_err:.4f}
        - Mede a incerteza da nossa estimativa do coeficiente
        - Quanto menor, mais confiável é nossa estimativa
        - Com mais dados, o erro padrão diminui
        
        **Intervalo de confiança (95%) do coeficiente:**
        - Aproximadamente: {slope:.4f} ± {1.96 * std_err:.4f}
        - Ou seja: [{slope - 1.96*std_err:.4f}, {slope + 1.96*std_err:.4f}]
        - Em 95% das vezes, o verdadeiro coeficiente está nesse intervalo
        """)


# Rodapé
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p><strong>FGV Comunicação - Introdução à Ciência de Dados</strong></p>
    <p>Prof. Matheus C. Pestana</p>
</div>
""", unsafe_allow_html=True)
