"""python check_bg.py bg_test.csv — сравнение расшифровок, стандартная библиотека Python 3.10+."""
import csv, re, sys, collections
from pathlib import Path

def tokens(text):
    return re.findall(r"[а-яa-z0-9]+", text.lower().replace("ё","е"))

def found(fragment, words):
    seq=tokens(fragment)
    return any(words[i:i+len(seq)]==seq for i in range(len(words)-len(seq)+1))

def distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nxt=[i]
        for j,y in enumerate(b,1):
            nxt.append(min(nxt[-1]+1,row[j]+1,row[j-1]+int(x!=y)))
        row=nxt
    return row[-1]

def main(path):
    with open(path,encoding="utf-8-sig",newline="") as f:
        rows=list(csv.reader(f,delimiter=";"))
    header=rows.pop(0)
    if len(header)<6 or any(len(row)!=len(header) for row in rows):
        sys.exit("Проверьте разделитель CSV (точка с запятой) и число столбцов.")
    cols=[i for i in range(4,len(header)) if any(row[i].strip() for row in rows)]
    if not cols:
        sys.exit("Нет расшифровок. Вставьте результаты в столбцы справа. Пустое распознавание обозначьте ∅.")
    paired=[r for r in rows if all(r[i].strip() for i in cols)]
    print(f"Общие записи для сравнения {len(paired)} из {len(rows)}")
    if not paired:
        sys.exit("Для выбранных конфигураций нет общих записей.")
    for i in cols:
        print(header[i])
        groups=collections.defaultdict(list)
        for row in paired:
            category=row[1] if row[1] in ("Контроль","Отрицание") else "Игровая речь"
            groups[category].append(row)
        for name, items in groups.items():
            w=e=k=h=0
            misses=[]
            for row in items:
                ref=tokens(row[2])
                hyp=tokens(row[i])
                w+=len(ref)
                e+=distance(ref,hyp)
                for fragment in row[3].split("/"):
                    k+=1
                    if found(fragment,hyp):
                        h+=1
                    else:
                        misses.append(row[0]+" («"+fragment+"»)")
            print(f"  {name} | точные фрагменты {h}/{k} | WER {e/max(1,w):.1%}")
            if misses:
                print("  Пропуски или замены — "+", ".join(misses))
if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1] / "data/bg_test.csv")
