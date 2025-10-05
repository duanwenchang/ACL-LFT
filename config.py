from agents import Distributed_Agent
from central_agent import CentralAgent

DIC_AGENTS = {
    "Distributed_Agent": Distributed_Agent,
    "Central_Agent": CentralAgent,
}

DIC_PATH = {
    "PATH_TO_MODEL": "model/default",
    "PATH_TO_WORK_DIRECTORY": "records/default",
}

DIC_BASE_AGENT_CONF = {
    "LEARNING_RATE": 0.001,
    "GAMMA": 0.99,  
    "EPSILON": 1.0,  
    "EPSILON_DECAY": 0.95,  
    "EPSILON_MIN": 0.2,  
    "TAU": 0.005, 
    "TARGET_UPDATE_FREQ": 20,
}


