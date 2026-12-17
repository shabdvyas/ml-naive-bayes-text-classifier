"""Classify short texts with multinomial Naive Bayes and Laplace smoothing."""
import math,re
from collections import Counter
def tokens(s): return re.findall(r"[a-z']+",s.lower())
class NaiveBayes:
    def fit(self,docs,labels):
        self.classes=sorted(set(labels)); self.vocab=set(); counts={c:Counter() for c in self.classes}; totals=Counter(); docs_c=Counter()
        for d,l in zip(docs,labels):
            docs_c[l]+=1
            for t in tokens(d): self.vocab.add(t); counts[l][t]+=1; totals[l]+=1
        self.counts,self.totals,self.prior=counts,totals,{c:docs_c[c]/len(docs) for c in self.classes}; return self
    def scores(self,text):
        out={}
        for c in self.classes:
            s=math.log(self.prior[c]); denom=self.totals[c]+len(self.vocab)
            for t in tokens(text): s+=math.log((self.counts[c][t]+1)/denom)
            out[c]=s
        return out
    def predict(self,text):
        sc=self.scores(text); return max(sc,key=sc.get)
    def top_words(self,c,k=5): return [w for w,_ in self.counts[c].most_common(k)]
def main():
    docs=["win free money now prize","free offer claim cash prize","meeting agenda project deadline report","project report meeting schedule team","goal match team won trophy","match goal player scored win"]
    labels=["spam","spam","work","work","sport","sport"]
    m=NaiveBayes().fit(docs,labels)
    for c in m.classes: print(c,"top:",m.top_words(c))
    for t in ["free prize money","team meeting report","player goal match"]:
        print(repr(t),"->",m.predict(t),{k:round(v,2) for k,v in m.scores(t).items()})
if __name__=="__main__": main()
