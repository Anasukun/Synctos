import json
from collections import Counter

def analyze():
    print("Analyzing Training Labels...")
    with open("data/processed/graphs/train_labels.json", "r") as f:
        train_labels = json.load(f)
        
    train_counts = Counter(train_labels)
    total_train = sum(train_counts.values())
    
    print(f"Total Training Videos: {total_train}")
    print(f"Total Unique Classes: {len(train_counts)}")
    
    # Print top 10 and bottom 10
    sorted_train = train_counts.most_common()
    print("\nTop 15 Classes (by video count):")
    for name, count in sorted_train[:15]:
        print(f"{name}: {count} videos ({(count/total_train)*100:.2f}%)")
        
    print("\nBottom 15 Classes (by video count):")
    for name, count in sorted_train[-15:]:
        print(f"{name}: {count} videos ({(count/total_train)*100:.2f}%)")

if __name__ == "__main__":
    analyze()
