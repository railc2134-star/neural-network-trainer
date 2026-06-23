import numpy as np
X = np.array([
    [1, 1, 1, 0], 
    [1, 1, 0, 0], 
    [0, 1, 0, 1],
    [0, 0, 0, 1], 
    [0, 0, 0, 0]  ])

Y = np.array([[1], [1], [0], [0], [0]])
agent_weight=np.array([[0.8, 0.05],
                         [0.1, 0.7],
                         [0.1, 0.8],
                         [0.7, 0.1]])
agent_bias = np.array([[2.0, 3.0]])
boss_weight=np.array([[0.8], 
                      [0.2]])
boss_bias=5.0
lr=0.5

for epoch in range(5000):
    z_agents=(X @ agent_weight)+agent_bias
    agents_prediction=1/(1+np.exp(-z_agents))
    z_boss=(agents_prediction @ boss_weight)+boss_bias
    boss_prediction= 1/(1+np.exp(-z_boss))
    error_boss=boss_prediction - Y
    boss_fault=(agents_prediction.T @ error_boss)
    error_agent=(error_boss @ boss_weight.T)*(agents_prediction)*(1-agents_prediction)
    agent_fault= X.T @error_agent
    boss_weight-=lr * boss_fault
    boss_bias-=lr *np.mean(error_boss)
    agent_weight-=lr*agent_fault
    agent_bias -= lr * np.mean(error_agent, axis=0, keepdims=True)

print("Boss Prediction after Training:\n", boss_prediction)
print(f"boss bias after training {boss_bias}")
print("=== AGENT 1 (Technical Specialist) ===")

print("Weights:", agent_weight[:, 0])
print("Bias:", agent_bias[0, 0])
print("\n=== AGENT 2 (Behavioral Specialist) ===")

print("Weights:", agent_weight[:, 1])
print("Bias:", agent_bias[0, 1])
np.save('w_hidden.npy', agent_weight)
np.save('b_hidden.npy', agent_bias)
np.save('w_boss.npy', boss_weight)
np.save('b_boss.npy', boss_bias)
print("Brain Saved to Disk!")
