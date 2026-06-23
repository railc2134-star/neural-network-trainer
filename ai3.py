import numpy as np
X = np.array([[0,0],
              [1,1]])
Y=np.array([[0],[1]])
agent_weights =np.array([[0.8 ,0.4],
            [0.2 ,0.6]])
agent_bias=np.array([[2.0 , 3.0]])
boss_weight=np.array([[0.7],
              [0.8]])
boss_bias=4
lr = 0.5
for epoch in range(500):
    z_agent=(X @ agent_weights) + agent_bias
    agent_prediction=1/(1+np.exp(-z_agent))
    z_boss=(agent_prediction @ boss_weight)+boss_bias
    boss_prediction=1/(1+np.exp(-z_boss))
    error_boss=boss_prediction-Y
    boss_fault=(agent_prediction.T @ error_boss)
    error_agent = (error_boss @ boss_weight.T) * (agent_prediction * (1 - agent_prediction))
    agent_fault = X.T @error_agent
    agent_weights-=lr * agent_fault
    boss_weight-=lr*boss_fault
    agent_bias -= lr * np.mean(error_agent, axis=0, keepdims=True)
    boss_bias-=lr*np.mean(error_boss)
    if epoch % 100 == 0:
        loss = np.mean(error_boss**2)
        print(f"Epoch {epoch} Loss: {loss:.4f}")