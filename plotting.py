# code copied from: https://github.com/dennybritz/reinforcement-learning/blob/master/lib/plotting.py

import matplotlib
import numpy as np
import pandas as pd
from collections import namedtuple
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def plot_value_function(V, title="Value Function",
                        directory = None, file_name = None,
                        show = False, policy=False):
    """
    Plots the value function as a surface plot.

    code initially copied from:
    https://github.com/dennybritz/reinforcement-learning/blob/master/lib/plotting.py
    Some additions made to allow for plotting a policy
    """
    min_x = min(k[0] for k in V.keys())
    max_x = max(k[0] for k in V.keys())
    min_y = min(k[1] for k in V.keys())
    max_y = max(k[1] for k in V.keys())

    x_range = np.arange(min_x, max_x + 1)
    y_range = np.arange(min_y, max_y + 1)
    X, Y = np.meshgrid(x_range, y_range)

    # Find value for all (x, y) coordinates
    Z_noace = np.apply_along_axis(
        lambda _: V.get((_[0], _[1], False), np.nan),
        2,
        np.dstack([X, Y]))
    Z_ace = np.apply_along_axis(
        lambda _: V.get((_[0], _[1], True), np.nan),
        2,
        np.dstack([X, Y]))
    def plot_policy(X, Y, Z, title, fig, ax):
        """"
        Plots a policy as a red-blue colormapped table
        """
        cmap = matplotlib.colors.ListedColormap(["steelblue", "indianred"])
        norm = matplotlib.colors.BoundaryNorm(
            [-0.5, 0.5, 1.5], cmap.N
        )
        mesh = ax.pcolormesh(
            X, Y, Z,
            cmap=cmap,
            norm=norm,
            shading="nearest"
        )
        ax.set_title(title, size=32)
        ax.set_xlabel("Player Sum", size= 22)
        ax.set_ylabel("Dealer Showing", size=22)
        ax.set_xticks(np.arange(X.min() - 0.5, X.max() + 1, 1),
              minor=True)
        ax.set_yticks(np.arange(Y.min() - 0.5, Y.max() + 1, 1),
                    minor=True)
        ax.grid(which="minor", color="black", linewidth=0.5)
        ax.tick_params(which="minor", length=0)
        ax.tick_params(axis="both", labelsize=18)
        return mesh

    def plot_surface(X, Y, Z, title, fig, ax):
        """
        Plots value function as a 3d surface
        """
        surf = ax.plot_surface(X, Y, Z, rstride=1, cstride=1,
                               cmap=matplotlib.cm.viridis, vmin=-1.0, vmax=1.5)
        ax.set_xlabel('Player Sum', size=22, labelpad = 20)
        ax.set_ylabel('Dealer Showing', size=22, labelpad=20)
        ax.set_zlim([-1.0, 1.5])
        ax.set_zlabel('Value', size=22, labelpad=8)
        ax.set_title(title, size=32)
        ax.view_init(ax.elev, -120)
        ax.tick_params(axis="both", labelsize=18)
        return surf
        
    plotting_method = plot_policy if policy else plot_surface
    projection = None if policy else "3d"
    fig, (ax_no_ace, ax_ace) = plt.subplots(
        nrows=2,
        ncols=1,
        subplot_kw={"projection" : projection},
        layout="constrained",
        figsize=(10, 20))
    mappable = plotting_method(X, Y, Z_noace, "No Ace", fig, ax_no_ace)

    cbar = fig.colorbar(
    mappable,
    ax=[ax_no_ace, ax_ace],
    location="right",
    pad=0.03,
    shrink=0.8
    )
    if policy:
        cbar.set_ticks([0, 1])
        cbar.set_ticklabels(["Stay", "Hit"], size=22)
        ax_no_ace.set_xlabel("")
    else:
        cbar.set_label("Value", size=22)

    
    plotting_method(X, Y, Z_ace, "Ace", fig, ax_ace)

    plt.savefig(directory + file_name, dpi=800, bbox_inches = 'tight')

    if show:
        fig.show()


def plot_avg_reward_episode(path, env_types, ndecks):
    """
    Function which plots the average return over episodes

    path: path to the folder where the data resides
    env_types: list with the env types you want to plot
    ndecks: a list with the decks that you want to plot
    save_path: optional path of where to save the fig.
    """
    def load_df(path, env_type, ndecks):
        assert env_type in ["hand_MC", "hand", "sum"]
        path_to_file = "{}/{}_state_{}.txt".format(path, env_type, ndecks)
        df = pd.read_table(path_to_file, sep=",")
        df['env_type'] = env_type
        df['ndecks'] = ndecks
        return df

    df_l = []
    for env in env_types:
        for deck in ndecks:
            df_l.append(load_df(path, env, deck))
    df = pd.concat(df_l)

    fig, ax = plt.subplots(figsize=(8,6))
    lab= []
    for label, df in df.groupby(["env_type", "ndecks"]):
        lab.append(label)
        ax.plot(df['episode'], df['avg_reward'], label=label)

    lgd = ax.legend(title="(State space, ndecks)", loc='upper center',
                    bbox_to_anchor=(0.5, -0.1),
              shadow=False, ncol=2, framealpha=0.0, fontsize=22)
    ax.set_xlabel("episode", size=22)
    ax.set_ylabel("avg. reward", size=22)
    return fig, lgd
