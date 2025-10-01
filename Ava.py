import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('arq_dengue.csv', delimiter=';')
print("Dados originais:")
print(df.head())
print(f"\nForma dos dados: {df.shape}")
print(f"\nTipos de dados:\n{df.dtypes}")

## Transformando os registros
df_transformed = df.copy()

categorical_columns = ['dor_muscular', 'falta_apetite', 'manchas_vermelhas', 'dengue']

for col in categorical_columns:
    df_transformed[col] = df_transformed[col].map({'sim': 1, 'nao': 0})

print("Dados após transformação (valores 'sim'->1 e 'nao'->0):")
print(df_transformed.head())

### Dividindo base de dados em Treinamento e Teste
X = df_transformed[['febre ', 'dor_muscular', 'falta_apetite', 'manchas_vermelhas']]  

y = df_transformed['dengue']

print("Features (X):")
print(X.head())
print(f"\nTarget (y):")
print(y.head())
print(f"\nForma dos dados:")
print(f"X: {X.shape}")
print(f"y: {y.shape}")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

print(f"\nDivisão dos dados:")
print(f"Treino - X: {X_train.shape}, y: {y_train.shape}")
print(f"Teste - X: {X_test.shape}, y: {y_test.shape}")

## Aplicanto KNeighborsClassifier
neigh = KNeighborsClassifier()

neigh.fit(X_train, y_train)

print("Modelo KNeighborsClassifier treinado com sucesso!")
print(f"Parâmetros do modelo: {neigh.get_params()}")

y_pred = neigh.predict(X_test)

print(f"\nPredições realizadas:")
print(f"Valores reais: {y_test.tolist()}")
print(f"Predições:     {y_pred.tolist()}")

## Matriz de Confusão e Acurácia

cm = confusion_matrix(y_test, y_pred)
print("Matriz de Confusão:")
print(cm)


accuracy = accuracy_score(y_test, y_pred)
print(f"\nAcurácia do modelo: {accuracy:.4f} ({accuracy*100:.2f}%)")


plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Não Dengue', 'Dengue'], 
            yticklabels=['Não Dengue', 'Dengue'])
plt.title('Matriz de Confusão - KNeighborsClassifier')
plt.xlabel('Predito')
plt.ylabel('Real')
plt.show()

print(f"\nAnálise detalhada:")
print(f"Verdadeiros Negativos (TN): {cm[0,0]}")
print(f"Falsos Positivos (FP): {cm[0,1]}")
print(f"Falsos Negativos (FN): {cm[1,0]}")
print(f"Verdadeiros Positivos (TP): {cm[1,1]}")

if cm[1,1] + cm[1,0] > 0:  
    sensitivity = cm[1,1] / (cm[1,1] + cm[1,0])
    print(f"Sensibilidade (Taxa de Verdadeiros Positivos): {sensitivity:.4f}")

if cm[0,0] + cm[0,1] > 0:  
    specificity = cm[0,0] / (cm[0,0] + cm[0,1])
    print(f"Especificidade (Taxa de Verdadeiros Negativos): {specificity:.4f}")