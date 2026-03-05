import numpy as np
import pandas as pd

# Criando um dataframe ficticio
np.random.seed (18) # Garante a reprodução do experimento
n = 1000 # Quantidade de clientes que queremos gerar dados ficticios

df = pd.DataFrame({
    "ID": range(1, n+1),
    "Idade": np.random.randint(18, 65, n),
    "Renda": np.random.uniform(2000, 3000, n).round(2),
    "Região": np.random.choice(["Norte", "Sul", "Leste", "Oeste"], n)
})

print(df.head())

# Amostragem Aleatória Simples

amostra_simples = df.simple(n=1000, random_state=33) # Random State tem o mesmo paple do seed
amostra_simples.head()

# Iria precisar da tabela

# Amostragem Aleatória Sistematica
intervalo = np.random.randint(1, 50) # Gera intervalo com base na quantidade de resgistros
amostra_sistematica = df.iloc[::intervalo, :]
amostra_sistematica.head()

# Precisaria da tabela

# Amostragem Estratificada
from  sklearn.model_selection import train_test_split

amostra_estratificada, _ = train_test_split(df, test_size= 0.5, stratify=df["Região"])
amostra_estratificada.head()