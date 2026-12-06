import csv
import random
from pathlib import Path

from blackjack_extended import BlackjackEnvExtend
from blackjack_base import BlackjackEnvBase
from RL import learn_Q, learn_MC
import pandas as pd
from plotting import plot_value_function
import numpy as np


def greedy_policy(Q):
    return {state : np.argmax(q) for state, q in Q.items()}

def greedy_value_function(Q):
    return {state : np.max(q) for state, q in Q.items()}


def main(): 
    seed = 2026
    decks = 6
    episodes = 2*10**7

    gamma = 1
    epsilon = 0.05
    omega = 0.77
    c = 0.1
    omega = 0.5
    epsilon_decay = True

    methods = pd.DataFrame(
        columns=["name", 
                 "method", 
                 "env", 
                 "gamma",
                 "epsilon", 
                 "omega", 
                 "c", 
                 "epsilon_decay", 
                 "Q", 
                 "average reward", 
                 "counts"])
    methods.loc[0] = {
        "name" : "Q-learning on S2",
        "method" : learn_Q, 
        "env" : BlackjackEnvBase(decks=decks, seed=seed), 
        "gamma" : 1.0,
        "epsilon" : 0.05, 
        "omega" : 0.5,
        "c" : 0.1,
        "epsilon_decay" : True}
    """ methods.loc[1] = {
        "name" : "Q-learning on S1",
        "method" : learn_Q, 
        "env" : BlackjackEnvExtend(decks=decks, seed=seed), 
        "gamma" : 1.0,
        "epsilon" : 0.05, 
        "omega" : 0.6,
        "c" : 0.1,
        "epsilon_decay" : True} """

    methods = methods.astype({ # To be able to store these
    "Q": object,
    "average reward": object,
    "counts": object
    })
    for i, method in methods.iterrows():
        print(i)
        Q, avg_reward, counts = method["method"](
            method["env"],
            episodes,
            gamma=method["gamma"],
            omega=method["omega"],
            epsilon=method["epsilon"],
            init_val=0.0,
            episode_file=str(
                "data/episode" +
                method["name"].replace(' ', '') +
                ".csv"),
            c=method["c"],
            epsilon_decay=method["epsilon_decay"]
        )
        methods.at[i, "Q"] = Q
        methods.at[i, "average reward"] = avg_reward
        methods.at[i, "counts"] = counts
        
        policy = greedy_policy(Q)
        value_function = greedy_value_function(Q)
        plot_value_function(
            policy, 
            directory="figures/", 
            file_name=method["name"].replace(" ", "") + 
            "_policy.pdf", 
            policy=True)
        plot_value_function(
            value_function, 
            directory="figures/", 
            file_name=method["name"].replace(" ", "") +
            "_value.pdf")

if __name__=='__main__':
    main()