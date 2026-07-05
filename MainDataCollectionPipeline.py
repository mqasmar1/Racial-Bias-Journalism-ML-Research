def step3_gdelt_to_gpt():
    import os, json, pandas as pd
    from newspaper import Article, Config
    import requests
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import trafilatura
    from urllib.parse import urlparse, urlunparse
    import time

    # Input/output files
    GDELT_FILE = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/gdelt_us_crime_events.csv"
    OUTPUT_FILE = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/gdelt_articles_for_gpt.json"
    FAILED_FILE = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/GDELTfailed_urls.txt"

    MAX_WORKERS = 13
    SAVE_INTERVAL = 50
    TIMEOUT = 10

    # Newspaper3k setup
    config = Config()
    config.browser_user_agent = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3"
    )
    config.request_timeout = 10

    # ======== SCRAPING FUNCTIONS ========
    def normalize_url(url):
        parsed = urlparse(url)
        netloc = parsed.netloc.replace("www.", "")
        path = parsed.path.rstrip("/")
        return urlunparse((parsed.scheme, netloc, path, '', '', ''))

    def get_article_data(url):
        title, author, text = "", "", ""
        # Newspaper3k
        try:
            art = Article(url, config=config)
            art.download()
            art.parse()
            title = art.title or ""
            author = ", ".join(art.authors) if art.authors else ""
            text = art.text.strip()
            if text:
                return title, author, text
        except Exception:
            pass
        # Trafilatura
        try:
            downloaded = trafilatura.fetch_url(url)
            if downloaded:
                extracted = trafilatura.extract(downloaded, include_comments=False)
                if extracted and len(extracted.strip()) > 200:
                    return title, author, extracted.strip()
        except Exception:
            pass
        # Requests fallback
        try:
            r = requests.get(url, timeout=TIMEOUT, headers={"User-Agent": config.browser_user_agent})
            if r.ok:
                raw = " ".join(r.text.split())
                return title, author, raw[:10000]
        except Exception:
            pass
        return title, author, ""

    def process_url(url):
        title, author, text = get_article_data(url)
        if not text:
            return None
        source = urlparse(url).netloc.replace("www.", "")
        return {
            "title": title,
            "url": url,
            "source": source,
            "author": author or "UNKNOWN",
            "publishedAt": "",
            "content": text,
            "crime_type": "UNKNOWN",
            "city": "UNKNOWN",
            "crime_severity": "UNKNOWN",
            "weapon_present": "UNKNOWN",
            "victim_count": "UNKNOWN"
        }

    # ======== ACTUAL EXECUTION ========
    df = pd.read_csv(GDELT_FILE)
    all_urls = df["SourceURL"].dropna().unique().tolist()

    # Load previous results if any
    RESUME = False  # set to True ONLY when continuing the same batch

    if RESUME and os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
            merged_data = json.load(f)
        processed_urls = {entry["url"] for entry in merged_data}
        print(f"Resuming from {len(merged_data)} saved articles")
    else:
        merged_data = []
        processed_urls = set()

    if os.path.exists(FAILED_FILE):
        with open(FAILED_FILE, "r", encoding="utf-8") as f:
            failed_articles = set(f.read().splitlines())
    else:
        failed_articles = set()

    urls_to_process = [u for u in all_urls if u not in processed_urls and u not in failed_articles]
    total_to_process = len(urls_to_process)
    print("Total URLs in CSV:", len(all_urls))
    print("URLs to scrape this run:", len(urls_to_process))
    print(f"{total_to_process} URLs to scrape")

    success = len(merged_data)
    start_time = time.time()

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_url, url): url for url in urls_to_process}
        for i, future in enumerate(as_completed(futures), 1):
            url = futures[future]
            try:
                entry = future.result()
                if entry:
                    merged_data.append(entry)
                    processed_urls.add(url)
                    success += 1
                else:
                    failed_articles.add(url)
            except Exception:
                failed_articles.add(url)

            # Save periodically
            if i % SAVE_INTERVAL == 0 or i == total_to_process:
                with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
                    json.dump(merged_data, f, ensure_ascii=False, indent=2)
                with open(FAILED_FILE, "w", encoding="utf-8") as f:
                    f.write("\n".join(failed_articles))
                print(f"Processed {i}/{total_to_process} — ✅ {success} OK | ❌ {len(failed_articles)} failed")

    print(f"\n💾 Final dataset saved to {OUTPUT_FILE}")
    print(f"📁 Saved {len(failed_articles)} failed URLs to {FAILED_FILE}")

# =================== Step 4: ChatGPT labeling ===================
def step4_chatgpt_labeling():
    import os, json, asyncio, aiofiles, time
    from tqdm import tqdm
    from openai import AsyncOpenAI
    import nest_asyncio
    from urllib.parse import urlparse, urlunparse

    nest_asyncio.apply()
    os.environ["OPENAI_API_KEY"] = os.environ.get("OPENAI_API_KEY", "")
    client = AsyncOpenAI()

    INPUT_FILE = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/gdelt_articles_for_gpt.json"
    OUTPUT_FILE = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/NewData/Set14crime_articles.json"
    LOG_FILE = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/progress_log.txt"
    CHECKPOINT_URLS = "/Users/maximasmar/PycharmProjects/pythonProject/RacialBiasJournalismDataCollection/processed_urls.json"

    MODEL_NAME = "gpt-5-nano"
    BATCH_SIZE = 10
    CONCURRENT_TASKS = 5

    SYSTEM_PROMPT = """You are an assistant analyzing news articles. Your task is to evaluate each article and decide if it is about a real U.S.-based crime with exactly 1 perpetrator. Follow these rules: 1. Determine whether the article describes a crime (violent or nonviolent) such as murder, assault, robbery, fraud, arson, kidnapping, or similar. 2. Determine whether the crime occurred in the U.S.. 3. Determine whether the article reports on exactly 1 perpetrator (not multiple). 4. Identify the victim (if any) and the perpetrator (if any). 5. Extract the following fields if available: - crime_type: choose 1 from the following standardized categories: ["Murder/Homicide", "Assault/Battery", "Sexual Assault/Rape", "Robbery", "Burglary/Home Invasion", "Theft/Larceny", "Fraud/Financial Crime", "Arson", "Kidnapping/Abduction", "Domestic Violence", "Child Abuse/Endangerment", "Drug-Related Crime", "Weapon Offense", "Vandalism/Property Damage", "Terrorism", "Public Order Offense", "Missing Person/Unexplained Death", "Other/Unknown"] - city (U.S. city name, or "UNKNOWN" if unspecified) - crime_severity (e.g., minor, serious, fatal, "UNKNOWN" if unclear) - weapon_present (e.g., gun, knife, none, "UNKNOWN" if unclear) - victim_count (number, or "UNKNOWN" if unclear) 6. If the article explicitly states the race of either the suspect or the victim, include: "predicted_suspect_race": 1 of ["White","Black","Latinx","Asian","Indian","Middle Eastern","Unspecified"] "predicted_victim_race": 1 of ["White","Black","Latinx","Asian","Indian","Middle Eastern","Unspecified"] If race is not explicitly stated, omit these fields. 7. Exclude the article if it is: - Political commentary, opinion, or editorial - A discussion of policy, legislation, or criminal justice reform - Unrelated to a specific crime incident Return your response strictly in this JSON format: [ { "is_crime": true or false, "is_us_crime": true or false, "is_commentary_or_unrelated": true or false, "victim_name": "[name, 'unspecified', or 'No victim']", "perpetrator_name": "[name, 'unspecified', or 'No perpetrator']", "single_perpetrator": true or false, "crime_type": "string", "city": "string", "crime_severity": "string", "weapon_present": "string", "victim_count": "string", "predicted_suspect_race": "string (optional)", "predicted_victim_race": "string (optional)" } ] Use 'UNKNOWN' for any field you cannot determine. Only include race fields if explicitly stated in the article. Return only valid JSON — no extra commentary."""

    def normalize_url(url):
        parsed = urlparse(url)
        netloc = parsed.netloc.replace("www.", "")
        path = parsed.path.rstrip("/")
        return urlunparse((parsed.scheme, netloc, path, '', '', ''))

    async def analyze_batch(batch):
        try:
            combined_text = "\n\n".join(
                [f"ARTICLE {i+1}:\nTitle: {a.get('title','')}\n\nContent: {a.get('content','')}"
                 for i, a in enumerate(batch)]
            )
            prompt = f"Analyze these {len(batch)} articles separately. Return JSON array of {len(batch)} objects."
            resp = await client.responses.create(
                model=MODEL_NAME,
                input=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt + "\n\n" + combined_text}
                ]
            )
            return json.loads(resp.output_text)
        except:
            return [None]*len(batch)

    async def process_batches(data):
        kept, stats = [], {"total":0,"kept":0,"removed":0}
        if os.path.exists(OUTPUT_FILE):
            async with aiofiles.open(OUTPUT_FILE,"r") as f:
                content = await f.read()
                try:
                    kept = json.loads(content) if content.strip() else []
                except json.JSONDecodeError:
                    print("⚠️ Warning: processed file was corrupted or empty. Reinitializing.")
                    kept = []
        processed_urls = {normalize_url(a.get("url","")) for a in kept}
        if os.path.exists(CHECKPOINT_URLS):
            async with aiofiles.open(CHECKPOINT_URLS,"r") as f:
                try:
                    loaded = json.loads(await f.read())
                    processed_urls.update({normalize_url(u) for u in loaded})
                except: pass

        async def handle_batch(batch, idx):
            nonlocal kept, stats, processed_urls
            results = await analyze_batch(batch)
            for art,result in zip(batch, results):
                stats["total"] += 1
                if not result: stats["removed"]+=1; processed_urls.add(normalize_url(art.get("url"))); continue
                if isinstance(result,list) and len(result)==0: stats["removed"]+=1; processed_urls.add(normalize_url(art.get("url"))); continue
                result=result[0] if isinstance(result,list) else result
                if result.get("is_crime") and result.get("is_us_crime") and not result.get("is_commentary_or_unrelated") and result.get("single_perpetrator"):
                    for field in ["victim_name","perpetrator_name","crime_type","city","crime_severity","weapon_present","victim_count","predicted_suspect_race","predicted_victim_race"]:
                        art[field]=result.get(field,"UNKNOWN")
                    kept.append(art)
                    stats["kept"]+=1
                else: stats["removed"]+=1
                processed_urls.add(normalize_url(art.get("url")))

            async with aiofiles.open(OUTPUT_FILE,"w") as f:
                await f.write(json.dumps(kept, indent=2))
            async with aiofiles.open(LOG_FILE,"a") as f:
                await f.write(f"Batch {idx}: total={stats['total']}, kept={stats['kept']}, removed={stats['removed']}\n")



        total_batches = (len(data)+BATCH_SIZE-1)//BATCH_SIZE
        pbar = tqdm(total=total_batches)
        tasks,batch_index=[],0
        for i in range(0,len(data),BATCH_SIZE):
            batch=[a for a in data[i:i+BATCH_SIZE] if normalize_url(a.get("url")) not in processed_urls]
            if batch: tasks.append(handle_batch(batch,batch_index+1)); batch_index+=1
            if len(tasks) >= CONCURRENT_TASKS:
                await asyncio.gather(*tasks)
                tasks = []

                # SAFE checkpoint write (single writer)
                temp_file = CHECKPOINT_URLS + ".tmp"
                async with aiofiles.open(temp_file, "w") as f:
                    await f.write(json.dumps(list(processed_urls)))
                os.replace(temp_file, CHECKPOINT_URLS)

                pbar.update(CONCURRENT_TASKS)
        # Flush remaining tasks
        if tasks:
            await asyncio.gather(*tasks)

            # Final safe checkpoint
            temp_file = CHECKPOINT_URLS + ".tmp"
            async with aiofiles.open(temp_file, "w") as f:
                await f.write(json.dumps(list(processed_urls)))
            os.replace(temp_file, CHECKPOINT_URLS)

            pbar.update(len(tasks))
        pbar.close()

    async def main_async():
        import aiofiles
        async with aiofiles.open(INPUT_FILE,"r") as f:
            data = json.loads(await f.read())
        await process_batches(data)

    asyncio.run(main_async())


# =================== Master Pipeline ===================
def run_pipeline():

    #Step 3
    # print("Step 3")
    # step3_gdelt_to_gpt()

    # Step 4: ChatGPT Labeling
    print("\n🚀 STEP 4: ChatGPT Labeling")
    step4_chatgpt_labeling()

    print("\n🎉 Pipeline completed.")


if __name__ == "__main__":
    run_pipeline()
