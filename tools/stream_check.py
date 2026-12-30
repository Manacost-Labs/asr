"""Integration check for partial, file, abort and optional Metal protocols."""
import subprocess
import sys
import wave
from engine import FULL, WORKER, ROOT, phrases, receive
from tools.smoke import frame


def exercise(p,audio,spoken):
    def send(code, data=b""):
        p.stdin.write(frame(code,data))
        p.stdin.flush()

    print("Device",receive(p.stdout,b"R") or "cpu")
    hints=phrases(FULL)
    send(b"D",hints)
    send(b"B",bytes(32000))
    assert not receive(p.stdout,b"L")
    send(b"X")
    send(b"S",hints)
    drafts=[]
    for i in range(0,len(audio),10240):
        send(b"A",audio[i:i+10240])
        send(b"P")
        text=receive(p.stdout,b"P")
        if text and (not drafts or text!=drafts[-1]):
            drafts.append(text)
    send(b"F")
    final=receive(p.stdout,b"T")
    assert bool(drafts)==spoken and bool(final)==spoken
    print("Live drafts",len(drafts),"final",repr(final))
    send(b"D",hints)
    pieces=[]
    for i in range(0,len(audio),64000):
        send(b"B",audio[i:i+64000])
        pieces.append(receive(p.stdout,b"L"))
    send(b"E")
    pieces.append(receive(p.stdout,b"L"))
    assert any(pieces)==spoken
    print("File",repr(" ".join(filter(None,pieces))))
    send(b"S")
    send(b"P")
    assert receive(p.stdout,b"P")==""
    send(b"X")
    send(b"Q")


if __name__=="__main__":
    audio=bytes(64000)
    if len(sys.argv)>1:
        with wave.open(sys.argv[1]) as w:
            audio=w.readframes(w.getnframes())
    with subprocess.Popen([WORKER,ROOT/"models","--metal"],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
        exercise(p,audio,len(sys.argv)>1)
        assert p.wait(timeout=45)==0
