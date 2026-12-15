
import asyncio
import aiohttp
import json

BASE_URL = "https://play.limitlesstcg.com/api"


async def main():
    timeout = aiohttp.ClientTimeout(total=30)

    async with aiohttp.ClientSession(timeout=timeout) as session:

        # 1. Retrieve recent VGC tournaments
        async with session.get(
            f"{BASE_URL}/tournaments",
            params={"game": "VGC", "limit": 50}
        ) as response:
            response.raise_for_status()
            tournaments = await response.json()

        print(f"Found {len(tournaments)} VGC tournaments.")

        # Prioritize larger tournaments
        tournaments.sort(
            key=lambda t: t.get("players", 0),
            reverse=True
        )

        # 2. Find a tournament with team lists enabled
        selected = None
        details = None

        for tournament in tournaments[:10]:
            tournament_id = tournament["id"]

            async with session.get(
                f"{BASE_URL}/tournaments/{tournament_id}/details"
            ) as response:
                response.raise_for_status()
                current_details = await response.json()

            print(
                tournament["name"],
                "-",
                tournament["players"],
                "players",
                "- Team lists:",
                current_details.get("decklists")
            )

            if current_details.get("decklists"):
                selected = tournament
                details = current_details
                break

        if selected is None:
            print("No tournament with team lists found.")
            return

        print("\nSelected tournament:")
        print(selected["name"])
        print("ID:", selected["id"])

        # 3. Retrieve tournament standings
        async with session.get(
            f"{BASE_URL}/tournaments/{selected['id']}/standings"
        ) as response:
            response.raise_for_status()
            standings = await response.json()

        print(f"\nRetrieved {len(standings)} standings.")

        # 4. Inspect available team lists
        teams = [
            player for player in standings
            if player.get("decklist")
        ]

        print(f"Players with team lists: {len(teams)}")

        # Print one raw team list
        if teams:
            print("\nExample player:")
            print(teams[0]["name"])

            print("\nRaw team data:")
            print(json.dumps(
                teams[0]["decklist"],
                indent=4
            ))
        else:
            print("No submitted team lists in standings.")

        # Save raw response for inspection
        with open("limitless_test_standings.json", "w") as file:
            json.dump(standings, file, indent=4)

        print("\nSaved standings to limitless_test_standings.json")


if __name__ == "__main__":
    asyncio.run(main())
