
import asyncio
import aiohttp
import pandas as pd
import limitless
import os
import re

from bs4 import BeautifulSoup


# Only collect tournaments with these IDs
# Source must be either "vgc" or "api"
SELECTED_TOURNAMENTS = [
    {
        "id": "0041",
        "source": "vgc"
    }
    # {
    #     "id": "6a9cfde3a4272c53be648a0e",
    #     "source": "api"
    # }
]


# Normalize Pokémon names to match the existing project format
def normalize_name(name):
    return str(name).strip().lower().replace(" ", "-")


# Retrieve a Limitless VGC tournament page
async def fetch_vgc_tournament(tournament_id, session):

    url = f"https://limitlessvgc.com/tournaments/{tournament_id}/standings"

    async with session.get(url) as response:
        if response.status != 200:
            raise Exception(f"VGC page returned status {response.status}")

        html = await response.text()

    soup = BeautifulSoup(html, "lxml")

    # Extract all visible text from the page
    lines = [
        line.strip()
        for line in soup.get_text("\n").splitlines()
        if line.strip()
    ]

    # Extract tournament name
    heading = soup.find("h1")
    event_name = heading.get_text(strip=True) if heading else tournament_id

    # Extract tournament date
    event_date = "Unknown"

    for line in lines:
        date_match = re.search(
            r"\d{1,2}(?:st|nd|rd|th)?\s+\w+\s+\d{4}",
            line
        )

        if date_match:
            event_date = date_match.group()
            break

    # Extract format if displayed
    event_format = "Unknown"

    for line in lines:
        if "Regulation Set" in line:
            event_format = line.replace("Regulation Set", "").strip()
            break

    # Each player section starts with a placement such as:
    # 1st Joseph Ugarte
    # 2nd Andrew Figueras
    player_header = re.compile(
        r"^(\d+)(?:st|nd|rd|th)\s+(.+)$"
    )

    players = []
    current_player = None
    current_lines = []

    def finish_player():
        if current_player is None:
            return

        decklist = []

        # Each Pokémon has an Ability line.
        # The Pokémon name and item appear immediately before it.
        for i, line in enumerate(current_lines):

            if not line.startswith("Ability:"):
                continue

            if i < 2:
                continue

            pokemon_name = current_lines[i - 2]
            item = current_lines[i - 1]

            ability = line.replace("Ability:", "").strip()

            nature = "none"
            attacks = []

            # Nature appears after Ability
            if i + 1 < len(current_lines):
                nature_line = current_lines[i + 1]

                if nature_line.endswith("Nature"):
                    nature = nature_line.replace("Nature", "").strip()

            # Four moves appear after Nature
            move_start = i + 2

            if move_start < len(current_lines):
                for move in current_lines[move_start:move_start + 4]:
                    attacks.append(move)

            attacks = (attacks + ["none"] * 4)[:4]

            decklist.append({
                "name": pokemon_name,
                "item": item,
                "ability": ability,
                "nature": nature,
                "tera": "none",
                "attacks": attacks
            })

        if len(decklist) == 6:
            players.append({
                "name": current_player["name"],
                "placing": current_player["placing"],
                "decklist": decklist
            })
        else:
            print(
                f"Skipping {current_player['name']}: "
                f"found {len(decklist)} Pokémon instead of 6"
            )

    # Split the page into individual player sections
    for line in lines:

        match = player_header.match(line)

        if match:
            finish_player()

            current_player = {
                "placing": int(match.group(1)),
                "name": match.group(2)
            }

            current_lines = []

        elif current_player is not None:
            current_lines.append(line)

    finish_player()

    details = {
        "id": tournament_id,
        "name": event_name,
        "date": event_date,
        "format": event_format,
        "decklists": True
    }

    print(
        f"VGC tournament {tournament_id}: "
        f"parsed {len(players)} teams"
    )

    return {
        "tournament": {
            "id": tournament_id,
            "name": event_name,
            "source": "vgc"
        },
        "details": details,
        "standings": players
    }


# Retrieve a Limitless API tournament
async def fetch_api_tournament(tournament_id):

    # Retrieve tournament details
    details = await asyncio.to_thread(
        limitless.Tournament.get_details,
        id=tournament_id
    )

    # Skip invalid tournament IDs
    if isinstance(details, str):
        raise Exception(details)

    # Skip tournaments without team list submissions
    if not details.get("decklists"):
        raise Exception("Tournament has no team lists")

    # Retrieve tournament standings
    standings = await asyncio.to_thread(
        limitless.Tournament.get_standings,
        id=tournament_id
    )

    return {
        "tournament": {
            "id": tournament_id,
            "name": details.get("name", tournament_id),
            "source": "api"
        },
        "details": details,
        "standings": standings
    }


# Collect one tournament from either source
async def fetch_tournament(tournament, semaphore, session):

    async with semaphore:

        tournament_id = tournament["id"]
        source = tournament["source"]

        try:
            if source == "vgc":
                return await fetch_vgc_tournament(
                    tournament_id,
                    session
                )

            elif source == "api":
                return await fetch_api_tournament(
                    tournament_id
                )

            else:
                raise Exception(f"Unknown source: {source}")

        except Exception as e:
            print(
                f"Error collecting {tournament_id} "
                f"from {source}: {e}"
            )

            return None


# Retrieve selected tournaments
async def collect_tournaments():

    print(
        f"Collecting {len(SELECTED_TOURNAMENTS)} "
        f"selected tournaments."
    )

    semaphore = asyncio.Semaphore(5)

    timeout = aiohttp.ClientTimeout(total=30)

    async with aiohttp.ClientSession(timeout=timeout) as session:

        tasks = [
            fetch_tournament(
                tournament,
                semaphore,
                session
            )
            for tournament in SELECTED_TOURNAMENTS
        ]

        results = await asyncio.gather(*tasks)

    return [
        result
        for result in results
        if result is not None
    ]


# Convert collected tournament data into DataFrames
def build_dataframes(tournament_data):

    team_rows = []
    pokemon_rows = []

    team_id = 1

    for tournament_result in tournament_data:

        tournament = tournament_result["tournament"]
        details = tournament_result["details"]
        standings = tournament_result["standings"]

        tournament_id = tournament["id"]
        event_name = tournament["name"]
        source = tournament["source"]

        event_date = details.get("date", "Unknown")
        event_format = details.get("format", "Unknown")

        # Use the appropriate tournament URL
        if source == "vgc":
            source_url = (
                f"https://limitlessvgc.com/tournaments/"
                f"{tournament_id}"
            )
        else:
            source_url = (
                f"https://play.limitlesstcg.com/tournament/"
                f"{tournament_id}"
            )

        for player in standings:

            decklist = player.get("decklist")

            # Skip players without submitted team lists
            if not isinstance(decklist, list):
                continue

            # Our existing analysis expects six Pokémon per team
            if len(decklist) != 6:
                continue

            placement = player.get("placing")

            if placement is None:
                placement = player.get("placement")

            record = player.get("record") or {}

            team_row = {
                "team_id": team_id,
                "source_url": source_url,
                "player_name": player.get("name", "Unknown"),
                "player_id": player.get("player", "Unknown"),
                "country": player.get("country", "Unknown"),
                "placement": placement,
                "event_name": event_name,
                "event_date": event_date,
                "format": event_format,
                "wins": record.get("wins", 0),
                "losses": record.get("losses", 0),
                "ties": record.get("ties", 0)
            }

            # Extract the six Pokémon
            for slot, pokemon in enumerate(decklist, start=1):

                pokemon_id = pokemon.get("id") or normalize_name(
                    pokemon.get("name", "none")
                )

                team_row[f"pokemon_{slot}"] = pokemon_id

                # Extract individual Pokémon information
                attacks = pokemon.get("attacks") or []
                attacks = (attacks + ["none"] * 4)[:4]

                pokemon_rows.append({
                    "team_id": team_id,
                    "slot": slot,
                    "name": pokemon_id,
                    "display_name": pokemon.get("name", "Unknown"),
                    "item": normalize_name(
                        pokemon.get("item") or "none"
                    ),
                    "ability": normalize_name(
                        pokemon.get("ability") or "none"
                    ),
                    "nature": normalize_name(
                        pokemon.get("nature") or "none"
                    ),
                    "tera": normalize_name(
                        pokemon.get("tera") or "none"
                    ),
                    "move_1": normalize_name(attacks[0]),
                    "move_2": normalize_name(attacks[1]),
                    "move_3": normalize_name(attacks[2]),
                    "move_4": normalize_name(attacks[3])
                })

            team_rows.append(team_row)
            team_id += 1

    return (
        pd.DataFrame(team_rows),
        pd.DataFrame(pokemon_rows)
    )


# Main collection function
async def collect_vgc_data():

    tournament_data = await collect_tournaments()

    teams_df, pokemon_df = build_dataframes(tournament_data)

    print(f"\nCollected {len(teams_df)} teams.")
    print(f"Collected {len(pokemon_df)} Pokémon entries.")

    return teams_df, pokemon_df


# Run independently for testing
if __name__ == "__main__":

    teams, pokemon = asyncio.run(
        collect_vgc_data()
    )

    # Use the existing project output directory
    output_dir = os.path.join("outputs", "data")
    os.makedirs(output_dir, exist_ok=True)

    # Prevent failed collections from overwriting existing data
    if teams.empty:
        print(
            "\nNo teams collected. "
            "Existing CSV files will not be overwritten."
        )
        exit()

    teams.to_csv(
        os.path.join(output_dir, "teams.csv"),
        index=False
    )

    pokemon.to_csv(
        os.path.join(output_dir, "pokemon_structured.csv"),
        index=False
    )

    print(f"\nSaved teams.csv to {output_dir}")
    print(f"Saved pokemon_structured.csv to {output_dir}")

