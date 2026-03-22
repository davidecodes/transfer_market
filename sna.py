import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import numpy as np
import matplotlib.pyplot as plt
from datautils import *
import networkx as nx
from collections import Counter
import powerlaw
import random
import community as community_louvain
import matplotlib.colors as mcolors

dir = '/Users/davideconte/Desktop/davideconte/calciomercato/Data/df_sna_featured.csv'

# define the df
df = pd.read_csv(dir)


### build the graph
# MultiDiGraph: directed graph that allows multiple edges between the same pair of nodes
# chosen because: (1) transfers have direction (seller → buyer),
# (2) the same two clubs can have multiple transfers across different seasons and players
G = nx.MultiDiGraph()

# add edges with attributes
# add a directed edge from the selling club to the buying club
# if the nodes do not exist yet, networkx creates them automatically
for _, row in df.iterrows():
    G.add_edge(
        row['from_club'], # source node: the club that sells the player
        row['to_club'], # target node: the club that buys the player
        weight=row['fee_eur'], # edge weight: transfer fee in euros
        season=row['season'], # metadata: season of the transfer
        player=row['player'], # metadata: name of the transferred player
        transfer_type=row['transfer_type'], # metadata: permanent, loan, free, etc.
        role=row['role'], # metadata: ATT, MID, DEF, GK
    )



print(f"Number of nodes (clubs):     {G.number_of_nodes()}")
print(f"Number of edges (transfers): {G.number_of_edges()}")

# graph density: ratio of existing edges to the maximum possible edges
# density = edges / (nodes * (nodes - 1)) for a directed graph
# a value close to 0 means the network is very sparse (expected in real-world networks)
print(f"Graph density:               {nx.density(G):.6f}")

# confirm the graph is directed: from_club → to_club is not the same as to_club → from_club
# selling is different from buying, so direction carries important information
print(f"Is directed:                 {nx.is_directed(G)}")

# number of self-loops: edges where a club transfers a player to itself
# 0 confirms that internal transfers were correctly removed during data cleaning
print(f"Number of self-loops:        {nx.number_of_selfloops(G)}")



print("\n")
print("\n")
print("\n")
print("\n")
print("\n")
print("\n")


### DESCRIPTIVE ANALYSIS OF THE NETWORK

### degree analysis
# in-degree: number of incoming transfers (how many clubs sold TO this club)
in_degree = dict(G.in_degree())

# out-degree: number of outgoing transfers (how many clubs this club sold TO)
out_degree = dict(G.out_degree())

# total degree: sum of in and out degree (overall market activity)
total_degree = {node: in_degree[node] + out_degree[node] for node in G.nodes()}

# convert to dataframes for easier analysis
df_degree = pd.DataFrame({
    'club': list(G.nodes()),
    'in_degree': [in_degree[n] for n in G.nodes()],
    'out_degree': [out_degree[n] for n in G.nodes()],
    'total_degree': [total_degree[n] for n in G.nodes()]
}).sort_values('total_degree', ascending=False).reset_index(drop=True)

print("=" * 60)
print("TOP 20 CLUBS BY TOTAL DEGREE (most active in the market)")
print("=" * 60)
print(df_degree.head(20).to_string(index=False))


### weighted degree analysis
# weighted in-degree: total fees SPENT by each club (sum of fees paid for incoming transfers)
weighted_in_degree = dict(G.in_degree(weight='weight'))

# weighted out-degree: total fees EARNED by each club (sum of fees received for outgoing transfers)
weighted_out_degree = dict(G.out_degree(weight='weight'))

# weighted total degree: total financial volume (spending + revenue)
weighted_total = {node: weighted_in_degree[node] + weighted_out_degree[node] for node in G.nodes()}

# convert to dataframe
df_weighted_degree = pd.DataFrame({
    'club': list(G.nodes()),
    'total_spent_eur': [weighted_in_degree[n] for n in G.nodes()],
    'total_earned_eur': [weighted_out_degree[n] for n in G.nodes()],
    'net_balance_eur': [weighted_out_degree[n] - weighted_in_degree[n] for n in G.nodes()]
}).sort_values('total_spent_eur', ascending=False).reset_index(drop=True)

# convert to millions for readability
# df_weighted_degree['total_spent_mln'] = (df_weighted_degree['total_spent_eur'] / 1_000_000).round(1)
# df_weighted_degree['total_earned_mln'] = (df_weighted_degree['total_earned_eur'] / 1_000_000).round(1)
# df_weighted_degree['total_volume_mln'] = (df_weighted_degree['total_volume_eur'] / 1_000_000).round(1)

# net balance: positive = earned more than spent, negative = spent more than earned
# df_weighted_degree['net_balance_mln'] = (
#     df_weighted_degree['total_earned_mln'] - df_weighted_degree['total_spent_mln']
# ).round(1)

# show top 20 clubs by total spent
print("Top 20 clubs by total spent on transfers:")
print(df_weighted_degree.head(20).to_string(index=False))

# top 20 clubs by total spent on transfers
print("Top 20 clubs by total spent on transfers (ascending):")
print(df_weighted_degree.head(20).sort_values('total_spent_eur', ascending=True).to_string(index=False))

# top 20 clubs by net balance (biggest earners)
print("Top 20 clubs by net balance (biggest earners):")
print(df_weighted_degree.sort_values('net_balance_eur', ascending=True)[-20:].to_string(index=False))

# top 20 clubs by net balance (biggest spenders)
print("Top 20 clubs by net balance (biggest spenders):")
print(df_weighted_degree.sort_values('net_balance_eur', ascending=False)[-20:].to_string(index=False))

# top 40 clubs by net balance (20 biggest earners + 20 biggest spenders)
top40 = pd.concat([
    df_weighted_degree.sort_values('net_balance_eur', ascending=True)[:20],    # earners
    df_weighted_degree.sort_values('net_balance_eur', ascending=False)[:20]    # spenders
])

print("Top 40 clubs by net balance (20 biggest earners + 20 biggest spenders):")
print(top40.to_string(index=False))



print("\n")
print("\n")
print("\n")
print("\n")
print("\n")
print("\n")




### DEGREE DISTRIBUTION
# extract in-degree and out-degree for all nodes as simple lists
in_degrees = [d for _, d in G.in_degree()]
out_degrees = [d for _, d in G.out_degree()]
total_degrees = [d for _, d in G.degree()]

# basic statistics on degree distribution
print("=" * 60)
print("DEGREE DISTRIBUTION — BASIC STATISTICS")
print("=" * 60)
print(f"{'':30} {'IN':>10} {'OUT':>10} {'TOTAL':>10}")
print("-" * 60)
print(f"{'Mean degree':30} {np.mean(in_degrees):>10.2f} {np.mean(out_degrees):>10.2f} {np.mean(total_degrees):>10.2f}")
print(f"{'Median degree':30} {np.median(in_degrees):>10.2f} {np.median(out_degrees):>10.2f} {np.median(total_degrees):>10.2f}")
print(f"{'Max degree (hub)':30} {np.max(in_degrees):>10.0f} {np.max(out_degrees):>10.0f} {np.max(total_degrees):>10.0f}")
print(f"{'Min degree':30} {np.min(in_degrees):>10.0f} {np.min(out_degrees):>10.0f} {np.min(total_degrees):>10.0f}")
print(f"{'Std deviation':30} {np.std(in_degrees):>10.2f} {np.std(out_degrees):>10.2f} {np.std(total_degrees):>10.2f}")

# degree distribution plot
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
plt.tight_layout()
plt.subplots_adjust(top=0.88)
fig.suptitle('Degree Distribution — Football Transfer Network',
             fontsize=16, fontweight='bold')

# histogram of total degree (linear scale) ---
axes[0].hist(total_degrees, bins=50, color='steelblue', edgecolor='white', alpha=0.8)
axes[0].set_title('Total Degree Distribution\n(linear scale)', fontweight='bold')
axes[0].set_xlabel('Degree')
axes[0].set_ylabel('Number of clubs')
# the long tail to the right confirms the presence of hubs
axes[0].axvline(np.mean(total_degrees), color='red', linestyle='--',
                label=f'Mean: {np.mean(total_degrees):.1f}')
axes[0].axvline(np.median(total_degrees), color='orange', linestyle='--',
                label=f'Median: {np.median(total_degrees):.1f}')
axes[0].legend()

# log-log plot of degree distribution ---
# in a power law network, the log-log plot shows a straight line
# P(k) ~ k^(-gamma) → log(P(k)) = -gamma * log(k) + const

# calculate degree frequency
degree_count = Counter(total_degrees)
# sort by degree
degrees_sorted = sorted(degree_count.keys())
# frequency of each degree (normalized = probability)
freq = [degree_count[d] / len(total_degrees) for d in degrees_sorted]

axes[1].loglog(degrees_sorted, freq, 'o', color='steelblue',
               alpha=0.7, markersize=4)
axes[1].set_title('Degree Distribution\n(log-log scale)', fontweight='bold')
axes[1].set_xlabel('Degree k (log scale)')
axes[1].set_ylabel('P(k) — probability (log scale)')
# if this plot shows a straight line → power law (scale-free network)
axes[1].grid(True, alpha=0.3)

# --- PLOT 3: in-degree vs out-degree scatter ---
axes[2].scatter(in_degrees, out_degrees, alpha=0.3, color='steelblue', s=10)
axes[2].set_title('In-degree vs Out-degree\nper club', fontweight='bold')
axes[2].set_xlabel('In-degree (transfers received)')
axes[2].set_ylabel('Out-degree (transfers sent)')
# add diagonal reference line: clubs above = sell more, below = buy more
max_val = max(max(in_degrees), max(out_degrees))
axes[2].plot([0, max_val], [0, max_val], 'r--', alpha=0.5, label='in = out')
axes[2].legend()

plt.tight_layout()
plt.savefig('degree_distribution.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nKey insight:")
print(f"Mean/Median ratio (total): {np.mean(total_degrees)/np.median(total_degrees):.1f}x")
print("→ A ratio >> 1 strongly suggests a heavy-tailed (power law) distribution")
print(f"→ The mean is {np.mean(total_degrees)/np.median(total_degrees):.1f}x higher than the median")
print("→ This confirms the presence of dominant hubs in the network")


### POWER LAW FIT
# we need to do a power law fit to verify that our distribution follows a power law distribution or other


print("\n")
print("\n")
print("\n")
print("\n")
print("\n")
print("\n")


### centrality measures
# degree centrality
# normalized version of degree: degree / (n-1)
# tells how connected a node is relative to the maximum possible connections
in_degree_centrality = nx.in_degree_centrality(G)
out_degree_centrality = nx.out_degree_centrality(G)

# pagerank
# a node is important if it is connected to other important nodes
# weight='weight' means clubs with higher fees have more influence
pagerank = nx.pagerank(G, weight='weight', alpha=0.85)

# betweennes centrality
# measures how often a node lies on the shortest path between two other nodes
# high betweenness = broker/bridge role in the network
# NOTE: expensive to compute on large graphs, we use k=500 approximation
betweenness = nx.betweenness_centrality(G, k=500, weight='weight', normalized=True)

# build df as summary
df_centrality = pd.DataFrame({
    'club': list(G.nodes()),
    'in_degree_centrality': [in_degree_centrality[n] for n in G.nodes()],
    'out_degree_centrality': [out_degree_centrality[n] for n in G.nodes()],
    'pagerank': [pagerank[n] for n in G.nodes()],
    'betweenness': [betweenness[n] for n in G.nodes()],
}).sort_values('pagerank', ascending=False).reset_index(drop=True)

print("=" * 80)
print("TOP 20 CLUBS BY PAGERANK (most influential in the transfer network)")
print("=" * 80)
print(df_centrality[['club', 'in_degree_centrality',
                      'out_degree_centrality', 'pagerank',
                      'betweenness']].head(20).to_string(index=False))

print("\n")
print("=" * 80)
print("TOP 20 CLUBS BY BETWEENNESS (biggest brokers/bridges in the network)")
print("=" * 80)
print(df_centrality[['club', 'betweenness', 'pagerank']]
      .sort_values('betweenness', ascending=False).head(20).to_string(index=False))

# there is something wrong with all the results for the betweenness


print("\n")
print("\n")
print("\n")
print("\n")
print("\n")
print("\n")




### connected components
# weekly connected components (WCC)
# ignores edge direction: two clubs are in the same WCC
# if there is ANY path between them (directed or not)
wccs = list(nx.weakly_connected_components(G))

print("=" * 60)
print("WEAKLY CONNECTED COMPONENTS (WCC)")
print("=" * 60)
print(f"Number of WCCs:              {len(wccs)}")
print(f"Size of largest WCC:         {max(len(c) for c in wccs)}")
print(f"Size of smallest WCC:        {min(len(c) for c in wccs)}")
print(f"% of nodes in largest WCC:   {max(len(c) for c in wccs) / G.number_of_nodes() * 100:.2f}%")

# show size distribution of WCCs
wcc_sizes = sorted([len(c) for c in wccs], reverse=True)
print(f"\nTop 10 WCC sizes: {wcc_sizes[:10]}")

print("\n")

# strongly connected components (SCC)
# respects edge direction: two clubs are in the same SCC
# only if there is a directed path from A to B AND from B to A
# in transfer terms: club A sold to B AND at some point B sold back to A
sccs = list(nx.strongly_connected_components(G))

print("=" * 60)
print("STRONGLY CONNECTED COMPONENTS (SCC)")
print("=" * 60)
print(f"Number of SCCs:              {len(sccs)}")
print(f"Size of largest SCC:         {max(len(c) for c in sccs)}")
print(f"Size of smallest SCC:        {min(len(c) for c in sccs)}")
print(f"% of nodes in largest SCC:   {max(len(c) for c in sccs) / G.number_of_nodes() * 100:.2f}%")

# show size distribution of SCCs
scc_sizes = sorted([len(c) for c in sccs], reverse=True)
print(f"\nTop 10 SCC sizes: {scc_sizes[:10]}")

# giant component analysis
# extract the largest WCC for further analysis
largest_wcc = max(wccs, key=len)
G_giant = G.subgraph(largest_wcc).copy()

print("\n")
print("=" * 60)
print("GIANT COMPONENT STATISTICS")
print("=" * 60)
print(f"Nodes in giant component:    {G_giant.number_of_nodes()}")
print(f"Edges in giant component:    {G_giant.number_of_edges()}")
print(f"Density of giant component:  {nx.density(G_giant):.6f}")

# clubs NOT in the giant component (isolated or peripheral)
isolated_clubs = [node for wcc in wccs if len(wcc) == 1 for node in wcc]
print(f"\nIsolated clubs (size 1 WCC): {len(isolated_clubs)}")
print("Examples:", isolated_clubs[:10])



### path analysis
G_simple = nx.DiGraph()

for u, v, data in G.edges(data=True):
    if G_simple.has_edge(u, v):
        # if edge already exists, sum the weights and count transfers
        G_simple[u][v]['weight'] += data['weight']
        G_simple[u][v]['transfers'] += 1
    else:
        G_simple.add_edge(u, v,
                         weight=data['weight'],
                         transfers=1)

print(f"MultiDiGraph edges: {G.number_of_edges()}")
print(f"DiGraph edges:      {G_simple.number_of_edges()}")

# convert to undirected for path analysis
G_undirected = G_simple.to_undirected()

# extract largest WCC from G_simple
largest_wcc_simple = max(nx.weakly_connected_components(G_simple), key=len)
G_giant_simple = G_simple.subgraph(largest_wcc_simple).copy()
G_giant_undirected = G_giant_simple.to_undirected()

print("=" * 60)
print("PATH ANALYSIS")
print("=" * 60)

# average shortest path length approximated with 500 random nodes
nodes_sample = random.sample(list(G_giant_undirected.nodes()), 500)

path_lengths = []
for node in nodes_sample:
    lengths = nx.single_source_shortest_path_length(G_giant_undirected, node)
    path_lengths.extend(lengths.values())

avg_path_length = np.mean(path_lengths)
print(f"Average shortest path length (approx): {avg_path_length:.4f}")

# diameter approximated using the sample
max_path = max(path_lengths)
print(f"Diameter (approx):                     {max_path}")

# clustering coefficient
avg_clustering = nx.average_clustering(G_giant_undirected)
print(f"Average clustering coefficient:        {avg_clustering:.4f}")

# random graph baseline
n = G_giant_undirected.number_of_nodes()
k = np.mean([d for _, d in G_giant_undirected.degree()])
random_avg_path = np.log(n) / np.log(k)
random_clustering = k / n

print(f"\nRandom graph baseline:")
print(f"Expected avg path length (random):     {random_avg_path:.4f}")
print(f"Expected clustering (random):          {random_clustering:.4f}")

print("\n")
print("=" * 60)
print("SMALL WORLD PROPERTY CHECK")
print("=" * 60)
print(f"Avg path length — network:  {avg_path_length:.4f}")
print(f"Avg path length — random:   {random_avg_path:.4f}")
print(f"Clustering — network:       {avg_clustering:.4f}")
print(f"Clustering — random:        {random_clustering:.4f}")

# small world index sigma > 1 indicates small world property
sigma = (avg_clustering / random_clustering) / (avg_path_length / random_avg_path)
print(f"\nSmall World Index (sigma):  {sigma:.4f}")
if sigma > 1:
    print("→ The network HAS the small-world property (sigma > 1)")
else:
    print("→ The network does NOT have the small-world property (sigma < 1)")


print("\n")
print("\n")
print("\n")
print("\n")
print("\n")
print("\n")




### visualization
# for visualization we use G_simple (DiGraph, no multi-edges)
# and filter to top clubs only to avoid a cluttered graph

# FILTER: keep only clubs with degree > threshold
# with 2195 nodes the graph would be unreadable
# we keep only the most connected clubs

# for threshold in [100, 150, 200, 250, 300]:
#    nodes = [n for n in G_simple.nodes()
#             if G_simple.in_degree(n) + G_simple.out_degree(n) > threshold]
#    print(f"Threshold {threshold:4d}: {len(nodes):4d} nodes")

# filter graph to top clubs by degree
degree_threshold = 150
top_nodes = [n for n in G_simple.nodes()
             if G_simple.in_degree(n) + G_simple.out_degree(n) > degree_threshold]

G_viz = G_simple.subgraph(top_nodes).copy()

# node size proportional to PageRank 
pagerank_viz = nx.pagerank(G_viz, weight='weight', alpha=0.85)
node_sizes = [pagerank_viz[n] * 50000 for n in G_viz.nodes()]

# node color proportional to in-degree (buying activity)
in_degrees_viz = [G_viz.in_degree(n) for n in G_viz.nodes()]
node_colors = in_degrees_viz

# edge width proportional to total fee ---
edge_weights = [G_viz[u][v]['weight'] / 5e7 for u, v in G_viz.edges()]

# layout
pos = nx.nx_agraph.graphviz_layout(G_viz, prog='neato')


# plotting
fig, ax = plt.subplots(figsize=(22, 16))

# draw edges
nx.draw_networkx_edges(
    G_viz, pos,
    width=[max(0.1, w) for w in edge_weights],
    alpha=0.15,
    edge_color='#444444',
    arrows=True,
    arrowsize=8,
    ax=ax
)

# draw nodes (color = in-degree, size = pagerank)
nodes = nx.draw_networkx_nodes(
    G_viz, pos,
    node_size=node_sizes,
    node_color=node_colors,
    cmap=plt.cm.plasma,
    alpha=0.9,
    ax=ax
)

# colorbar to explain node color
plt.colorbar(nodes, ax=ax, label='In-degree (number of transfers received)', shrink=0.5)

# labels only for top 30 clubs by pagerank
top_30 = sorted(pagerank_viz.items(), key=lambda x: x[1], reverse=True)[:30]
top_30_labels = {node: node for node, _ in top_30}
nx.draw_networkx_labels(
    G_viz, pos,
    labels=top_30_labels,
    font_size=7,
    font_weight='bold',
    ax=ax
)

ax.set_title('Football Transfer Network — Top Clubs (2015–2026)',
             fontsize=18, fontweight='bold', pad=20)
ax.axis('off')

plt.tight_layout()
plt.savefig('transfer_network.png', dpi=200, bbox_inches='tight', facecolor='white')
plt.show()


print("\n")
print("\n")
print("\n")
print("\n")
print("\n")
print("\n")




### temporal analysis
# get all seasons sorted
seasons = sorted(df['season'].unique())
print(f"Seasons in dataset: {seasons}")

# --- 7.1 BUILD ONE GRAPH PER SEASON ---
season_stats = []

for season in seasons:
    # filter dataframe for this season
    df_season = df[df['season'] == season]

    # build graph for this season
    G_season = nx.DiGraph()
    for _, row in df_season.iterrows():
        if G_season.has_edge(row['from_club'], row['to_club']):
            G_season[row['from_club']][row['to_club']]['weight'] += row['fee_eur']
            G_season[row['from_club']][row['to_club']]['transfers'] += 1
        else:
            G_season.add_edge(row['from_club'], row['to_club'],
                              weight=row['fee_eur'],
                              transfers=1)

    # calculate stats for this season
    total_fee = df_season['fee_eur'].sum() / 1e6  # in millions
    n_transfers = len(df_season)
    n_clubs = G_season.number_of_nodes()
    density = nx.density(G_season)
    avg_fee = df_season[df_season['fee_eur'] > 0]['fee_eur'].mean() / 1e6

    # top club by pagerank this season
    pr = nx.pagerank(G_season, weight='weight', alpha=0.85)
    top_club = max(pr, key=pr.get)

    season_stats.append({
        'season': season,
        'total_fee_mln': round(total_fee, 1),
        'n_transfers': n_transfers,
        'n_clubs': n_clubs,
        'density': round(density, 6),
        'avg_fee_mln': round(avg_fee, 1),
        'top_club_pagerank': top_club
    })

df_temporal = pd.DataFrame(season_stats)

print("=" * 90)
print("TEMPORAL NETWORK ANALYSIS — SEASON BY SEASON")
print("=" * 90)
print(df_temporal.to_string(index=False))


# plot temporal evolution
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle('Football Transfer Market — Temporal Evolution (2015–2026)',
             fontsize=16, fontweight='bold')

seasons_short = [s[:4] for s in df_temporal['season']]

# plot 1: total fee
axes[0,0].plot(seasons_short, df_temporal['total_fee_mln'],
               marker='o', color='steelblue', linewidth=2)
axes[0,0].set_title('Total Market Value (mln €)', fontweight='bold')
axes[0,0].set_ylabel('Million €')
axes[0,0].tick_params(axis='x', rotation=45)
axes[0,0].grid(True, alpha=0.3)

# plot 2: number of transfers
axes[0,1].plot(seasons_short, df_temporal['n_transfers'],
               marker='o', color='coral', linewidth=2)
axes[0,1].set_title('Number of Transfers', fontweight='bold')
axes[0,1].set_ylabel('Transfers')
axes[0,1].tick_params(axis='x', rotation=45)
axes[0,1].grid(True, alpha=0.3)

# plot 3: average fee
axes[1,0].plot(seasons_short, df_temporal['avg_fee_mln'],
               marker='o', color='green', linewidth=2)
axes[1,0].set_title('Average Transfer Fee (mln €)', fontweight='bold')
axes[1,0].set_ylabel('Million €')
axes[1,0].tick_params(axis='x', rotation=45)
axes[1,0].grid(True, alpha=0.3)

# plot 4: number of clubs
axes[1,1].plot(seasons_short, df_temporal['n_clubs'],
               marker='o', color='purple', linewidth=2)
axes[1,1].set_title('Number of Clubs Involved', fontweight='bold')
axes[1,1].set_ylabel('Clubs')
axes[1,1].tick_params(axis='x', rotation=45)
axes[1,1].grid(True, alpha=0.3)

# highlight covid season on all plots
for ax in axes.flat:
    ax.axvspan(4.5, 5.5, alpha=0.1, color='red', label='Covid-19')

plt.tight_layout()
plt.savefig('temporal_evolution.png', dpi=150, bbox_inches='tight')
plt.show()