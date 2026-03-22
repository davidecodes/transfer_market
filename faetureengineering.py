import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import numpy as np
import matplotlib.pyplot as plt
from datautils import *

# league level
# delete fee
# nan

dir = '/Users/davideconte/Desktop/davideconte/calciomercato/Data/dataset.csv'
df = pd.read_csv(dir)


### apply nation correction
df = map_country_and_continent(df)



### replace the foot values with foot probability

# right     28638
# left      10956
# both       1286
# d.n.d.      345

# where right = 70%, left = 27% and both = 3%

# first replca d.n.d with np.nan
df['foot'] = df['foot'].replace('d.n.d.', np.nan)

# probability calculation
probs = df['foot'].value_counts(normalize=True)
# print("_____________")
# print(probs)

# fillna with probability values
nan_mask = df['foot'].isna()
df.loc[nan_mask, 'foot'] = np.random.choice(probs.index, size=nan_mask.sum(), p=probs.values)

# print(df['foot'].value_counts())
# print("________________________")
# print(df['foot'].value_counts(normalize=True))




### manage Ritiro e Svincolato as retire and free agent in other_club and transfer_type
# replace in other club Ritiro with Retire and Svincolato with free agent
df.loc[df['other_club'].str.contains('Ritiro', case=False, na=False), 'other_club'] = 'retire'
df.loc[df['other_club'].str.contains('svincolato', case=False, na=False), 'other_club'] = 'free agent'
df.loc[df['other_club'].str.contains('pausa', case=False, na=False), 'other_club'] = 'career break'

# manage retire, if there is 'Ritiro' in other_club in transfer_type = retire
df.loc[df['other_club'].str.contains('retire', case=False, na=False), 'transfer_type'] = 'retire'
df.loc[df['other_club'].str.contains('free agent', case=False, na=False), 'transfer_type'] = 'free agent'
df.loc[df['other_club'].str.contains('career break', case=False, na=False), 'transfer_type'] = 'career break'




### Manage Market Value

# Market value NaN are set to 0 because they refer to players transitioning from youth teams
# to the first team, players who are retiring, or players who become free agents.
# In all these cases, the market value is not available or not relevant.
df['market_value'] = df['market_value'].fillna(0)


### manage internal trasfers
# if the team name is contained in other_club, it is an internal transfer (e.g. from youth team to first team)
# if other_club contains any part of the team name OR team contains any part of other_club
df.loc[
    df.apply(lambda row:
        # exact match
        str(row['team']).lower() == str(row['other_club']).lower() or
        # one fully contained in the other (e.g. "milan" in "ac milan u20")
        str(row['team']).lower() in str(row['other_club']).lower() or
        str(row['other_club']).lower() in str(row['team']).lower() or
        # at least 2 significant words in common (len > 3)
        len(set(w for w in str(row['team']).lower().split() if len(w) > 3) &
            set(w for w in str(row['other_club']).lower().split() if len(w) > 3)) >= 2 or
        # 1 significant word only if one of the two names is short (e.g. "Bayern" and "Bayern U19")
        (len(set(w for w in str(row['team']).lower().split() if len(w) > 3) &
             set(w for w in str(row['other_club']).lower().split() if len(w) > 3)) == 1 and
        (len(set(w for w in str(row['team']).lower().split() if len(w) > 3)) <= 1 or
         len(set(w for w in str(row['other_club']).lower().split() if len(w) > 3)) <= 1)),
        axis=1),
    'transfer_type'
] = 'internal transfer'

# check results
# print(df[df['transfer_type'] == 'Internal Transfer'][['team', 'other_club', 'player']].drop_duplicates().to_string())
# print(f"\nTotal internal transfers: {df[df['transfer_type'] == 'Internal Transfer'].shape[0]}")

### Manage height
# replace NaN in height with the mean height grouped by role
df['height'] = df.groupby('role')['height'].transform(
    lambda x: x.fillna(x.mean().round(2)))


### manage the only player without nationality
df.loc[df['player'] == 'Timon Fröhlich', 'nation'] = 'Germania'
df.loc[df['player'] == 'Timon Fröhlich', 'nation_en'] = 'Germany'
df.loc[df['player'] == 'Timon Fröhlich', 'continent'] = 'Europe'


### manage season for premier league
df.loc[df['league'] == 'Premier_League', 'season'] = df.loc[df['league'] == 'Premier_League', 'season'].apply(
    lambda x: f"{x}-{int(x)+1}" if '-' not in str(x) else x
)


### mapping club names for consistency
club_name_mapping = {
    # Serie A
    'Inter': 'Inter',
    'Milan': 'AC Milan',
    'Juve': 'Juventus FC',
    'Juventus': 'Juventus FC',
    'Atalanta': 'Atalanta',
    'Bologna': 'Bologna FC',
    'Roma': 'AS Roma',
    'Lazio': 'SS Lazio',
    'Fiorentina': 'ACF Fiorentina',
    'Torino': 'Torino FC',
    'Napoli': 'SSC Napoli',
    'Genoa': 'Genoa CFC',
    'Monza': 'AC Monza',
    'Verona': 'Hellas Verona',
    'Lecce': 'US Lecce',
    'Udinese': 'Udinese Calcio',
    'Cagliari': 'Cagliari Calcio',
    'Empoli': 'Empoli FC',
    'Parma': 'Parma Calcio',
    'Como': 'Como 1907',
    'Venezia': 'Venezia FC',
    'Sassuolo': 'US Sassuolo',
    'Pisa': 'Pisa Sporting Club',
    'Cremonese': 'US Cremonese',
    'Sampdoria': 'UC Sampdoria',
    'Palermo': 'US Città di Palermo',
    'Chievo': 'AC Chievo Verona',
    'Carpi': 'Carpi FC 1909',
    'Frosinone': 'Frosinone Calcio',
    'Spezia': 'Spezia Calcio',
    'Salernitana': 'US Salernitana',
    'Benevento': 'Benevento Calcio',
    'Crotone': 'FC Crotone',
    'SPAL 2013': 'SPAL 2013',
    'SPAL': 'SPAL',
    'Brescia': 'Brescia Calcio',
    'Pescara': 'Delfino Pescara 1936',

    # LaLiga
    'Atlético': 'Atlético de Madrid',
    'Atletico Madrid': 'Atlético de Madrid',
    'Barcellona': 'FC Barcellona',
    'Barcelona': 'FC Barcellona',
    'Real Madrid': 'Real Madrid',
    'Real Betis': 'Real Betis Balompié',
    'Siviglia': 'Siviglia FC',
    'Osasuna': 'CA Osasuna',
    'Real Sociedad': 'Real Sociedad',
    'Athletic Club': 'Athletic Bilbao',
    'Alavés': 'Deportivo Alavés',
    'Celta de Vigo': 'Celta de Vigo',
    'Celta Vigo': 'Celta de Vigo',
    'Valencia': 'Valencia CF',
    'Villarreal': 'Villarreal CF',
    'Getafe CF': 'Getafe CF',
    'Rayo Vallecano': 'Rayo Vallecano',
    'RCD Mallorca': 'RCD Mallorca',
    'Las Palmas': 'UD Las Palmas',
    'Girona FC': 'Girona FC',
    'Real Valladolid': 'Real Valladolid CF',
    'Leganés': 'CD Leganés',
    'CD Leganés': 'CD Leganés',
    'Espanyol': 'RCD Espanyol Barcellona',
    'Levante': 'Levante UD',
    'Elche': 'Elche CF',
    'Real Oviedo': 'Real Oviedo',
    'Málaga CF': 'Málaga CF',
    'Dep. La Coruña': 'Deportivo de La Coruña',
    'Granada': 'Granada CF',
    'Eibar': 'SD Eibar',
    'Sporting Gijón': 'Sporting de Gijón',
    'Cádiz': 'Cádiz CF',
    'UD Almería': 'UD Almería',
    'SD Huesca': 'SD Huesca',

    # Bundesliga
    'Bayern': 'FC Bayern Monaco',
    'FC Bayern München': 'FC Bayern Monaco',
    'B. Dortmund': 'Borussia Dortmund',
    'Dortmund': 'Borussia Dortmund',
    'Lipsia': 'RB Lipsia',
    'Union Berlino': '1.FC Union Berlino',
    'Leverkusen': 'Bayer 04 Leverkusen',
    'Eintracht': 'Eintracht Francoforte',
    'Wolfsburg': 'VfL Wolfsburg',
    'Magonza': '1.FSV Magonza 05',
    "Bor. M'gladbach": 'Borussia Mönchengladbach',
    'Colonia': '1.FC Colonia',
    'Hoffenheim': 'TSG 1899 Hoffenheim',
    'Werder Brema': 'SV Werder Brema',
    'Augusta': 'FC Augusta',
    'Stoccarda': 'VfB Stoccarda',
    'Darmstadt': 'SV Darmstadt 98',
    'Hertha BSC': 'Hertha BSC',
    'Schalke 04': 'FC Schalke 04',
    'Amburgo': 'Amburgo SV',
    'Hannover 96': 'Hannover 96',
    'St. Pauli': 'FC St. Pauli',
    'Norimberga': '1.FC Norimberga',
    'Greuther Fürth': 'SpVgg Greuther Fürth',
    'Düsseldorf': 'Fortuna Düsseldorf',
    'Arm. Bielefeld': 'Arminia Bielefeld',

    # Premier League
    'Arsenal': 'FC Arsenal',
    'Aston Villa': 'Aston Villa',
    'Bournemouth': 'AFC Bournemouth',
    'Brentford': 'FC Brentford',
    'Brighton': 'Brighton & Hove Albion',
    'Chelsea': 'Chelsea FC',
    'Crystal Palace': 'Crystal Palace',
    'Everton': 'FC Everton',
    'Fulham': 'FC Fulham',
    'Ipswich': 'Ipswich Town',
    'Leicester City': 'Leicester City',
    'Liverpool': 'FC Liverpool',
    'Man City': 'Manchester City',
    'Manchester Utd.': 'Manchester United',
    'Man Utd': 'Manchester United',
    'Newcastle': 'Newcastle United',
    "Nott'm Forest": 'Nottingham Forest',
    'Southampton': 'FC Southampton',
    'Tottenham': 'Tottenham Hotspur',
    'West Ham Utd.': 'West Ham United',
    'Wolverhampton': 'Wolverhampton Wanderers',
    'Burnley': 'FC Burnley',
    'Leeds': 'Leeds United',
    'Sunderland': 'AFC Sunderland',
    'Swansea City': 'Swansea City',
    'Stoke City': 'Stoke City',
    'West Brom': 'West Bromwich Albion',
    'Watford': 'FC Watford',
    'Norwich': 'Norwich City',
    'Luton': 'Luton Town',
    'Sheff Utd': 'Sheffield United',
    'Huddersfield': 'Huddersfield Town',
    'Hull City': 'Hull City',
    'Cardiff': 'Cardiff City',

    # Ligue 1
    'PSG': 'FC Paris Saint-Germain',
    'Olymp. Lione': 'Olympique Lione',
    'Monaco': 'AS Monaco',
    'Nizza': 'OGC Nizza',
    'Lille': 'LOSC Lilla',
    'Saint-Étienne': 'AS Saint Étienne',
    'Stade Rennes': 'Stade Rennes FC',
    'Marsiglia': 'Olympique Marsiglia',
    'Lorient': 'FC Lorient',
    'Strasburgo': 'RC Strasburgo',
    'Lens': 'RC Lens',
    'Troyes': 'ESTAC Troyes',
    'Clermont Foot': 'Clermont Foot 63',
    'Le Havre': 'Le Havre AC',
    'Tolosa': 'FC Tolosa',
    'Metz': 'FC Metz',
    'Brest': 'Stade Brest 29',
    'Montpellier': 'Montpellier HSC',
    'G. Bordeaux': 'FC Girondins Bordeaux',
}

df['other_club'] = df['other_club'].replace(club_name_mapping)



# save the df cleaned with all null values managed
# is the foundation dataset of this project, where to start all the analyses and feature engineering
# df.to_csv('df_cleaned.csv', index=False)



### FEATURE ENGINEERING


# build SNA dataframe using both directions to avoid missing clubs
# columns to keep (excluding 'fee' 'nation' and league)
cols = [
    # transfer info
    'team', 'other_club', 'season', 'transfer_type', 'fee_eur',
    # player info
    'player', 'age', 'role', 'position', 'nation_en', 'continent',
    # player physical
    'height', 'foot',
    # player value
    'market_value',
    # agent
    'agent'
]

# from 'in' records: other_club is the source
df_in = df[df['direction'] == 'in'][cols].copy()
df_in = df_in.rename(columns={'team': 'to_club', 'other_club': 'from_club'})

# from 'out' records: other_club is the destination
df_out = df[df['direction'] == 'out'][cols].copy()
df_out = df_out.rename(columns={'team': 'from_club', 'other_club': 'to_club'})

# combine and remove duplicates
df_sna = pd.concat([df_in, df_out], ignore_index=True)
df_sna = df_sna.drop_duplicates(subset=['player', 'season', 'fee_eur', 'from_club', 'to_club'])

print(f"Total transfers: {len(df_sna)}")
print(df_sna.info())


### save df_sna without faeturing
# df_sna.to_csv('df_sna.csv', index=False)



### feature engineering

### features for the players, important for the predictive model
# create a feature for the number of transfers per player
df_sna['player_transfers_count'] = df_sna.groupby('player')['player'].transform('count')

# number of different clubs
df_sna['player_clubs_count'] = df_sna.groupby('player')['from_club'].transform('nunique')

# age group
df_sna['age_group'] = pd.cut(df_sna['age'], bins=[0, 21, 25, 29, 33, 50],
                              labels=['young', 'development', 'prime', 'experienced', 'veteran'])


### feature on the values, important for the predictive model
# fee to market value ratio (is it a good deal?)
df_sna['fee_to_value_ratio'] = (df_sna['fee_eur'] / df_sna['market_value'].replace(0, np.nan)).round(2)


### features on the clubs, important for the SNA
# spending: to_club spende
spending = df_sna.groupby(['to_club', 'season'])['fee_eur'].sum().reset_index()
spending.columns = ['club', 'season', 'club_season_spending']

# revenue: from_club incassa
revenue = df_sna.groupby(['from_club', 'season'])['fee_eur'].sum().reset_index()
revenue.columns = ['club', 'season', 'club_season_revenue']

# transfers in/out
transfers_in = df_sna.groupby(['to_club', 'season'])['player'].count().reset_index()
transfers_in.columns = ['club', 'season', 'club_season_transfers_in']

transfers_out = df_sna.groupby(['from_club', 'season'])['player'].count().reset_index()
transfers_out.columns = ['club', 'season', 'club_season_transfers_out']

# merge all together
club_stats = spending.merge(revenue, on=['club', 'season'], how='outer') \
                     .merge(transfers_in, on=['club', 'season'], how='outer') \
                     .merge(transfers_out, on=['club', 'season'], how='outer') \
                     .fillna(0)

club_stats['club_season_balance'] = club_stats['club_season_revenue'] - club_stats['club_season_spending']

# merge back to df_sna
df_sna = df_sna.merge(club_stats, left_on=['to_club', 'season'], right_on=['club', 'season'], how='left')
df_sna = df_sna.drop(columns='club')




### save the final df_sna featured
# df_sna.to_csv('df_sna_featured.csv', index=False)




# create player time series dataframe with market value over seasons
# player_ts = df_sna.pivot_table(
#     index='player',
#     columns='season',
#     values='market_value',
#     aggfunc='mean'
# ).reset_index()

# rename columns to be more explicit
# player_ts.columns = ['player'] + [f'mv_{col}' for col in player_ts.columns[1:]]

# player_ts.to_csv('player_time_series.csv', index=False)
