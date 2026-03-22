import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import numpy as np
import matplotlib.pyplot as plt
import os


# function to manage the role, translate and create general role
def roles(df):

    # translate to english all the names of the position
    position_translation = {
        "Difensore centrale": "Centre-back",
        "Punta centrale": "Centre-forward",
        "Centrocampista": "Midfielder",
        "Portiere": "Goalkeeper",
        "Terzino destro": "Right-back",
        "Ala sinistra": "Left winger",
        "Trequartista": "Attacking midfielder",
        "Mediano": "Defensive midfielder",
        "Ala destra": "Right winger",
        "Terzino sinistro": "Left-back",
        "Seconda punta": "Second striker",
        "Esterno di destra": "Right midfielder",
        "Esterno di sinistra": "Left midfielder"
    }

    # replace the name with english version
    df["position"] = df["position"].replace(position_translation)

    # group teh position in general role
    role_group = {
        "Goalkeeper": "GK",
        "Centre-back": "DEF",
        "Right-back": "DEF",
        "Left-back": "DEF",
        "Defensive midfielder": "MID",
        "Midfielder": "MID",
        "Attacking midfielder": "MID",
        "Right midfielder": "MID",
        "Left midfielder": "MID",
        "Right winger": "ATT",
        "Left winger": "ATT",
        "Second striker": "ATT",
        "Centre-forward": "ATT"
    }

    # create new variables with the general roles
    df['role'] = df['position'].replace(role_group)

def convert_market_value(value):

    value = value.replace('€', '').strip()

    if 'mln' in value:
        number = float(value.replace('mln', '').replace(',', '.').strip())
        return int(number * 1_000_000)

    elif 'mila' in value:
        number = float(value.replace('mila', '').replace(',', '.').strip())
        return int(number * 1_000)

    # to call the function
    # df["market_value"] = df["market_value"].apply(convert_market_value)

    return None


def clean_transfer_fees(df, fee_col="fee"):
    df = df.copy()
    df["fee_eur"] = 0.0  # default
    df["transfer_type"] = None

    # ---------- Step 1: segnala maschere prima della pulizia ----------
    mask_loan_fee = df[fee_col].str.contains("Spesa prestito", na=False)
    mask_endloan = df[fee_col].str.contains("Fine prestito", na=False)

    # ---------- Step 2: pulizia stringhe ----------
    df[fee_col] = (
        df[fee_col]
        .str.replace("€", "", regex=False)
        .str.replace("Spesa prestito:", "", regex=False)
        .str.replace(r"Fine prestito.*", "", regex=True)
        .str.strip()
    )

    # ---------- Step 3: trasferimenti gratuiti / speciali ----------
    mask_free = df[fee_col].str.contains("gratuito", na=False)
    df.loc[mask_free, "transfer_type"] = "free"

    mask_loan = df[fee_col].str.lower() == "prestito"
    df.loc[mask_loan, "transfer_type"] = "loan"

    mask_free_agent = df[fee_col].str.lower() == "svincolato"
    df.loc[mask_free_agent, "transfer_type"] = "free_agent"

    mask_retirement = df[fee_col].str.lower() == "ritiro"
    df.loc[mask_retirement, "transfer_type"] = "retirement"

    # ---------- Step 4: fee numeriche ----------
    mask_mln = df[fee_col].str.contains("mln", na=False)
    mask_k = df[fee_col].str.contains("mila", na=False)

    df.loc[mask_mln, "fee_eur"] = (
        df.loc[mask_mln, fee_col]
        .str.replace("mln", "", regex=False)
        .str.replace(",", ".", regex=False)
        .astype(float) * 1_000_000
    )

    df.loc[mask_k, "fee_eur"] = (
        df.loc[mask_k, fee_col]
        .str.replace("mila", "", regex=False)
        .str.replace(",", ".", regex=False)
        .astype(float) * 1_000
    )

    # trasferimenti permanenti
    df.loc[(mask_mln | mask_k) & df["transfer_type"].isna(), "transfer_type"] = "permanent"

    # ---------- Step 5: prestiti e fine prestiti ----------
    df.loc[mask_loan_fee, "transfer_type"] = "loan"
    df.loc[mask_endloan, "transfer_type"] = "end_loan"

    # ---------- Step 6: valori mancanti ----------
    mask_missing = df[fee_col].isin(["?", "-", None, ""])
    df.loc[mask_missing, "fee_eur"] = 0
    df.loc[mask_missing & df["transfer_type"].isna(), "transfer_type"] = "not_defined"

    # ---------- Step 7: tutti i transfer_type ancora null ----------
    df["transfer_type"] = df["transfer_type"].fillna("not_defined")

    return df

def convert_height(df):
    df['height'] = (
        df['height']
        .astype(str)
        .str.replace(" m", "", regex=False)
        .str.replace(",", ".", regex=False)
        .replace("d.n.d.", np.nan)
    )

    df['height'] = pd.to_numeric(df['height'], errors='coerce')

    return df


def translate_foot(df):
    foot_translation = {
        "destro": "right",
        "sinistro": "left",
        "entrambi": "both"
    }
    df['foot'] = df['foot'].replace(foot_translation)

    return df

def manage_season(df):
    # works with all datasets but non with serie A 2025-2026 and La Liga

    # manage season
    df['season'] = df['season'].astype(int).astype(str) + '-' + (df['season'] + 1).astype(int).astype(str)

    return df



def map_country_and_continent(df, nation_col="nation"):
    # translate italian english country names
    country_it_to_en = {
        "Olanda": "Netherlands",
        "Italia": "Italy",
        "Spagna": "Spain",
        "Serbia": "Serbia",
        "Danimarca": "Denmark",
        "Brasile": "Brazil",
        "Macedonia del Nord": "North Macedonia",
        "Belgio": "Belgium",
        "Nigeria": "Nigeria",
        "Svezia": "Sweden",
        "Argentina": "Argentina",
        "Marocco": "Morocco",
        "Mali": "Mali",
        "Svizzera": "Switzerland",
        "Francia": "France",
        "Croazia": "Croatia",
        "Polonia": "Poland",
        "Canada": "Canada",
        "Uruguay": "Uruguay",
        "Iran": "Iran",
        "Albania": "Albania",
        "Austria": "Austria",
        "Montenegro": "Montenegro",
        "Costa d'Avorio": "Ivory Coast",
        "Ghana": "Ghana",
        "Stati Uniti": "United States",
        "Colombia": "Colombia",
        "Portogallo": "Portugal",
        "Inghilterra": "England",
        "Kosovo": "Kosovo",
        "Giamaica": "Jamaica",
        "Irlanda": "Ireland",
        "Grecia": "Greece",
        "Uzbekistan": "Uzbekistan",
        "Norvegia": "Norway",
        "Arabia Saudita": "Saudi Arabia",
        "Gambia": "Gambia",
        "Germania": "Germany",
        "Islanda": "Iceland",
        "Bosnia-Erzegovina": "Bosnia and Herzegovina",
        "Israele": "Israel",
        "Venezuela": "Venezuela",
        "Angola": "Angola",
        "Romania": "Romania",
        "Bulgaria": "Bulgaria",
        "Repubblica Ceca": "Czech Republic",
        "Paraguay": "Paraguay",
        "Algeria": "Algeria",
        "Ecuador": "Ecuador",
        "Cile": "Chile",
        "Finlandia": "Finland",
        "Cipro": "Cyprus",
        "Slovacchia": "Slovakia",
        "Indonesia": "Indonesia",
        "Iraq": "Iraq",
        "Camerun": "Cameroon",
        "Senegal": "Senegal",
        "RD del Congo": "DR Congo",
        "Scozia": "Scotland",
        "Georgia": "Georgia",
        "Slovenia": "Slovenia",
        "Lituania": "Lithuania",
        "Turchia": "Turkey",
        "Isole Faroe": "Faroe Islands",
        "Libia": "Libya",
        "Sierra Leone": "Sierra Leone",
        "Capo Verde": "Cape Verde",
        "Zambia": "Zambia",
        "Congo": "Congo",
        "Tunisia": "Tunisia",
        "Ungheria": "Hungary",
        "Lettonia": "Latvia",
        "Mauritania": "Mauritania",
        "Togo": "Togo",
        "Australia": "Australia",
        "Guinea-Bissau": "Guinea-Bissau",
        "Guinea Equatoriale": "Equatorial Guinea",
        "Niger": "Niger",
        "Ucraina": "Ukraine",
        "Regno Unito": "United Kingdom",
        "Galles": "Wales",
        "Irlanda del Nord": "Northern Ireland",
        "Messico": "Mexico",
        "Giappone": "Japan",
        "Corea del Sud": "South Korea",
        "Corea del Nord": "North Korea",
        "Cina": "China",
        "Sudafrica": "South Africa",
        "Nuova Zelanda": "New Zealand",
        "Russia": "Russia",
        "Perù": "Peru",
        "Moldavia": "Moldova",
        "Burkina Faso": "Burkina Faso",
        "Suriname": "Suriname",
        "Repubblica Dominicana": "Dominican Republic",
        "Guinea": "Guinea",
        "Guadalupa": "Guadeloupe",
        "Honduras": "Honduras",
        "Armenia": "Armenia",
        "Uganda": "Uganda",
        "Estonia": "Estonia",
        "San Marino": "San Marino",
        "Gabon": "Gabon",
        "Liechtenstein": "Liechtenstein",
        "Egitto": "Egypt",
        "St. Lucia": "Saint Lucia",
        "Bolivia": "Bolivia",
        "Repubblica Centrafricana": "Central African Republic",
        "Mozambico": "Mozambique",
        "Panama": "Panama",
        "Haiti": "Haiti",
        "Martinica": "Martinique",
        "Montserrat": "Montserrat",
        "Madagascar": "Madagascar",
        "Zimbabwe": "Zimbabwe",
        "Malta": "Malta",
        "Costarica": "Costa Rica",
        "Qatar": "Qatar",
        "Kazakistan": "Kazakhstan",
        "El Salvador": "El Salvador",
        "Malesia": "Malaysia",
        "Eritrea": "Eritrea",
        "Azerbaigian": "Azerbaijan",
        "Siria": "Syria",
        "Filippine": "Philippines",
        "Kenia": "Kenya",
        "Benin": "Benin",
        "Bielorussia": "Belarus",
        "Nuova Caledonia": "New Caledonia",
        "Lussemburgo": "Luxembourg",
        "Palestina": "Palestine",
        "Curacao": "Curaçao",
        "Comore": "Comoros",
        "nan": None,
        "Liberia": "Liberia",
        "Grenada": "Grenada",
        "Bangladesh": "Bangladesh",
        "Trinidad e Tobago": "Trinidad and Tobago",
        "Bermuda": "Bermuda",
        "Burundi": "Burundi",
        "Jersey": "Jersey",
        "Nicaragua": "Nicaragua",
        "Antigua e Barbuda": "Antigua and Barbuda",
        "Tanzania": "Tanzania",
        "Oman": "Oman",
        "Cuba": "Cuba",
        "Mauritius": "Mauritius",
        "Guiana francese": "French Guiana",
        "Chad": "Chad",
        "Laos": "Laos",
        "Giordania": "Jordan",
        "Emirati Arabi Uniti": "United Arab Emirates",
    }

    # continents
    country_to_continent = {
        # Europa
        "Netherlands": "Europe",
        "Italy": "Europe",
        "Spain": "Europe",
        "Serbia": "Europe",
        "Denmark": "Europe",
        "Belgium": "Europe",
        "Sweden": "Europe",
        "Switzerland": "Europe",
        "France": "Europe",
        "Croatia": "Europe",
        "Poland": "Europe",
        "Austria": "Europe",
        "Montenegro": "Europe",
        "Czech Republic": "Europe",
        "Slovakia": "Europe",
        "Slovenia": "Europe",
        "Lithuania": "Europe",
        "Latvia": "Europe",
        "Hungary": "Europe",
        "Ireland": "Europe",
        "England": "Europe",
        "Scotland": "Europe",
        "Wales": "Europe",
        "Northern Ireland": "Europe",
        "Portugal": "Europe",
        "Greece": "Europe",
        "Georgia": "Europe",
        "Kosovo": "Europe",
        "Russia": "Europe",
        "Moldova": "Europe",
        "Estonia": "Europe",
        "San Marino": "Europe",
        "Liechtenstein": "Europe",
        "Germany": "Europe",
        "Ukraine": "Europe",
        "Albania": "Europe",
        "North Macedonia": "Europe",
        "Bosnia and Herzegovina": "Europe",
        "Bulgaria": "Europe",
        "Romania": "Europe",
        "Norway": "Europe",
        "Turkey": "Europe",
        "Cyprus": "Europe",
        "Iceland": "Europe",
        "Finland": "Europe",
        "Faroe Islands": "Europe",
        "United Kingdom": "Europe",
        "Malta": "Europe",
        "Luxembourg": "Europe",
        "Belarus": "Europe",
        "Azerbaijan": "Europe",
        "Jersey": "Europe",

        # Africa
        "Nigeria": "Africa",
        "Morocco": "Africa",
        "Mali": "Africa",
        "Ivory Coast": "Africa",
        "Ghana": "Africa",
        "Algeria": "Africa",
        "Senegal": "Africa",
        "Tunisia": "Africa",
        "Angola": "Africa",
        "Guinea-Bissau": "Africa",
        "Equatorial Guinea": "Africa",
        "Cape Verde": "Africa",
        "Zambia": "Africa",
        "Mauritania": "Africa",
        "Togo": "Africa",
        "Sierra Leone": "Africa",
        "Niger": "Africa",
        "Congo": "Africa",
        "DR Congo": "Africa",
        "Libya": "Africa",
        "Burkina Faso": "Africa",
        "Guinea": "Africa",
        "Uganda": "Africa",
        "Gabon": "Africa",
        "Egypt": "Africa",
        "Central African Republic": "Africa",
        "Mozambique": "Africa",
        "Gambia": "Africa",
        "Cameroon": "Africa",
        "South Africa": "Africa",
        "Madagascar": "Africa",
        "Zimbabwe": "Africa",
        "Eritrea": "Africa",
        "Kenya": "Africa",
        "Benin": "Africa",
        "Liberia": "Africa",
        "Tanzania": "Africa",
        "Mauritius": "Africa",
        "Chad": "Africa",
        "Burundi": "Africa",
        "Comoros": "Africa",

        # Asia
        "Iran": "Asia",
        "Uzbekistan": "Asia",
        "Iraq": "Asia",
        "Saudi Arabia": "Asia",
        "Japan": "Asia",
        "South Korea": "Asia",
        "North Korea": "Asia",
        "China": "Asia",
        "Armenia": "Asia",
        "Israel": "Asia",
        "Indonesia": "Asia",
        "Kazakhstan": "Asia",
        "Malaysia": "Asia",
        "Syria": "Asia",
        "Philippines": "Asia",
        "Qatar": "Asia",
        "Palestine": "Asia",
        "Bangladesh": "Asia",
        "Oman": "Asia",
        "Jordan": "Asia",
        "United Arab Emirates": "Asia",
        "Laos": "Asia",

        # North America
        "United States": "North America",
        "Canada": "North America",
        "Jamaica": "North America",
        "Mexico": "North America",
        "Dominican Republic": "North America",
        "Honduras": "North America",
        "Guadeloupe": "North America",
        "Saint Lucia": "North America",
        "Panama": "North America",
        "Haiti": "North America",
        "Martinique": "North America",
        "Montserrat": "North America",
        "Costa Rica": "North America",
        "El Salvador": "North America",
        "Cuba": "North America",
        "Grenada": "North America",
        "Bermuda": "North America",
        "Nicaragua": "North America",
        "Antigua and Barbuda": "North America",
        "Trinidad and Tobago": "North America",
        "Curaçao": "North America",
        "French Guiana": "South America",

        # South America
        "Argentina": "South America",
        "Brazil": "South America",
        "Uruguay": "South America",
        "Colombia": "South America",
        "Paraguay": "South America",
        "Chile": "South America",
        "Ecuador": "South America",
        "Venezuela": "South America",
        "Peru": "South America",
        "Suriname": "South America",
        "Bolivia": "South America",


        # Oceania
        "Australia": "Oceania",
        "New Zealand": "Oceania",
        "New Caledonia": "Oceania"
    }

    # translation
    df["nation_en"] = df[nation_col].map(country_it_to_en).fillna(df[nation_col])
    # continent
    df["continent"] = df["nation_en"].map(country_to_continent).fillna("Other")

    return df


def manage_agents(df):
    # manage null values in agent
    df['agent'] = df['agent'].fillna('no_information')

    # delete the three dots
    df['agent'] = df['agent'].str.replace('...', '', regex=False)

    # delete extra space
    df['agent'] = df['agent'].str.strip()

    # translate family
    df['agent'] = df['agent'].replace({'Famiglia': 'family'})
    df['agent'] = df['agent'].replace({'Senza procuratore': 'no_agent'})

    return df


def process_league_files(dir_folder, save_folder, league_name):

    # how to call the function
    # process_league_files(
    # dir_folder='/Users/davideconte/Desktop/calciomercato/Ligue1',
    # save_folder='/Users/davideconte/Desktop/calciomercato/Ligue1_clean',
    # league_name='Ligue1'
    # )

    for file in os.listdir(dir_folder):
        if file.endswith(".csv"):
            path = os.path.join(dir_folder, file)
            df = pd.read_csv(path)

            roles(df)

            if "market_value" in df.columns:
                df["market_value"] = df["market_value"].apply(convert_market_value)
            if "fee" in df.columns:
                df = clean_transfer_fees(df)
            if "height" in df.columns:
                df = convert_height(df)
            if "foot" in df.columns:
                df = translate_foot(df)
            if "nation" in df.columns:
                df = map_country_and_continent(df)
            if "agent" in df.columns:
                df = manage_agents(df)

            df['league'] = league_name

            save_path = os.path.join(save_folder, file)
            df.to_csv(save_path, index=False)

    print("Finished")


def concat_leagues(league_dirs: dict, save_path: str):

    # how to call the function

    # league_dirs = {
    # "serie_a":        "/Users/davideconte/Desktop/davideconte/calciomercato/SerieA_clean",
    # "bundesliga":     "/Users/davideconte/Desktop/davideconte/calciomercato/Bundesliga_clean",
    # "laliga":         "/Users/davideconte/Desktop/davideconte/calciomercato/LaLiga_clean",
    # "premier_league": "/Users/davideconte/Desktop/davideconte/calciomercato/PremierLeague_clean",
    # "ligue1":         "/Users/davideconte/Desktop/davideconte/calciomercato/Ligue1_clean",
# }

# final_df = concat_leagues(
    # league_dirs=league_dirs,
    # save_path="/Users/davideconte/Desktop/davideconte/calciomercato/Data/dataset.csv"
# )

    df_list = []
    for dir in league_dirs.values():
        for file in os.listdir(dir):
            if file.endswith(".csv"):
                path = os.path.join(dir, file)
                df_list.append(pd.read_csv(path))

    final_df = pd.concat(df_list, ignore_index=True)
    final_df.to_csv(save_path, index=False)
    print(f"Concatenation complete: {len(final_df)} rows, {len(final_df.columns)} columns")

    return final_df
