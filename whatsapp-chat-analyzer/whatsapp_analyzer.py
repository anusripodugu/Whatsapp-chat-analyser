# 1. Import libraries
import re
from collections import Counter
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from google.colab import files

# 2. Upload and read the chat file
uploaded = files.upload()
file_name = next(iter(uploaded))
with open(file_name, "r", encoding="utf-8-sig") as file:
    raw_text = file.read()

# Remove hidden characters that some phones add
raw_text = raw_text.replace("\u202f", " ").replace("\u200e", "")

# 3. Read each message
# start = date and time at the beginning of a line
start = re.compile(
    r"^\[?(\d{1,2}/\d{1,2}/\d{2,4}),\s*"
    r"(\d{1,2}:\d{2}(?::\d{2})?(?:\s?[APap][Mm])?)"
    r"(?:\]\s*|\s-\s)(.*)$"
)
records, current = [], None
for line in raw_text.splitlines():
    match = start.match(line)
    if match:
        date_text, time_text, rest = match.groups()
        current = None  # system notices are skipped
        if ": " in rest:
            sender, message = rest.split(": ", 1)
            current = {"date": date_text, "time": time_text,
                       "sender": sender, "message": message}
            records.append(current)
    elif current:  # second line of a long message
        current["message"] += "\n" + line

df = pd.DataFrame(records)
if df.empty:
    raise ValueError("No messages found. Check the export format.")

# Day comes first (India), unless the file shows month first
parts = df["date"].str.split("/", expand=True).astype(int)
dayfirst = not (parts[1] > 12).any()
df["datetime"] = pd.to_datetime(
    df["date"] + " " + df["time"],
    dayfirst=dayfirst, format="mixed"
)
df = df.sort_values("datetime", kind="stable").reset_index(drop=True)
df["hour"] = df["datetime"].dt.hour
df["weekday"] = df["datetime"].dt.day_name()

# 4. Message counts
counts = df["sender"].value_counts()
print("Total messages:", len(df))
print("Participants:", len(counts))
print(counts)

# 5. Popular words (media and deleted notes are ignored)
stop_words = set("""the is am are a an and or to of in on for it this
that you we he she they me my your was were be but so at as with""".split())
skip = ("omitted", "message was deleted", "you deleted this message")
words = []
for message in df["message"]:
    text = message.lower()
    if any(s in text for s in skip):
        continue
    text = re.sub(r"http\S+", "", text)
    words += [w for w in re.findall(r"[a-z']+", text)
              if len(w) > 1 and w not in stop_words]
word_counts = Counter(words)
print("Top 15 words:", word_counts.most_common(15))

# 6. Activity by day and hour
days = ["Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday"]
day_counts = df["weekday"].value_counts().reindex(days, fill_value=0)
hour_counts = df["hour"].value_counts().sort_index()

# 7. Response gap (only when the sender changes)
df["gap"] = df["datetime"].diff().dt.total_seconds() / 60
replies = df[(df["sender"] != df["sender"].shift()) & df["gap"].notna()]
avg_gap = replies.groupby("sender")["gap"].mean()
print("Average response gap (minutes):")
print(avg_gap.round(2))

# 8. Messaging-style labels (first matching rule wins)
peak = df.groupby("sender")["hour"].agg(lambda h: h.mode()[0])

def label(person):
    if counts[person] == counts.max():
        return "Chatterbox"
    if peak[person] >= 21 or peak[person] < 5:
        return "Night Owl"
    if peak[person] < 9:
        return "Early Bird"
    if person in avg_gap.index and avg_gap[person] <= 10:
        return "Active Responder"
    return "Quiet Participant"

for person in counts.index:
    print(person, ":", label(person))

# 9. Charts
counts.sort_values().plot(kind="barh", figsize=(10, 5))
plt.title("Messages per Participant")
plt.xlabel("Number of messages")
plt.tight_layout()
plt.show()

if word_counts:
    top, freq = zip(*word_counts.most_common(10))
    plt.figure(figsize=(10, 5))
    plt.bar(top, freq)
    plt.title("Top 10 Words")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()

heat = pd.crosstab(df["weekday"], df["hour"])
heat = heat.reindex(index=days, columns=range(24), fill_value=0)
plt.figure(figsize=(13, 5))
sns.heatmap(heat, cmap="YlGnBu", linewidths=0.3)
plt.title("Chat Activity Heatmap")
plt.xlabel("Hour of day (0-23)")
plt.ylabel("Day of week")
plt.tight_layout()
plt.show()

# 10. Final summary
print("===== CHAT REPORT =====")
print("Total messages:", len(df))
print("Participants:", len(counts))
print("Most active participant:", counts.idxmax())
print("Most active day:", day_counts.idxmax())
print("Most active hour:", hour_counts.idxmax())
print("Top 5 words:", word_counts.most_common(5))
