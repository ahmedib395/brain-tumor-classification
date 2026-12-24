import json, numpy as np, sys
from scipy import stats
P=sys.argv[1]
r=json.load(open(P+'/results/results.json'))
cls=r['dataset']['classes']
out=[]
def pr(*a): out.append(' '.join(str(x) for x in a)); print(*a)
for m in ['EfficientNetB0','ResNet50']:
    d=r['models'][m]; cm=np.array(d['confusion_matrix'])
    pr('\n##',m,'CM rows=true cols=pred\n',cm)
    supp=cm.sum(1); tp=np.diag(cm); pred=cm.sum(0)
    prec=tp/pred; rec=tp/supp; f1=2*prec*rec/(prec+rec)
    acc=tp.sum()/cm.sum()
    pr('support',supp,'expected',[243,300,247,264])
    pr('acc recomputed %.4f  saved %.4f'%(acc,d['test']['accuracy']))
    pr('prec',np.round(prec,4),'\nrec',np.round(rec,4),'\nf1',np.round(f1,4))
    pr('macro P %.4f R %.4f F1 %.4f'%(prec.mean(),rec.mean(),f1.mean()), 'saved', {k:round(v,4) for k,v in d['test'].items()})
    pr('sklearn-style F1 per class from report', {c:round(d['test_report'][c]['f1-score'],4) for c in cls})
    pr('tumors predicted healthy (missed):', cm[0,1]+cm[2,1]+cm[3,1], 'of', supp[0]+supp[2]+supp[3], '| tumors predicted healthy per class', cm[[0,2,3],1])
    pr('meningioma->pituitary', cm[2,3], ' glioma->meningioma', cm[0,2], ' pituitary->meningioma', cm[3,2])
    # CV
    cv=d['cv']
    va=np.array([f['val_acc'] for f in cv]); ta=np.array([f['test_acc'] for f in cv])
    pr('val acc mean %.4f sd(ddof1) %.4f sd(ddof0) %.4f'%(va.mean(),va.std(ddof=1),va.std()))
    pr('test acc mean %.4f sd(ddof1) %.4f ; sd0 %.4f'%(ta.mean(),ta.std(ddof=1),ta.std()))
    pr('per-fold test', np.round(ta*100,2), 'val', np.round(va*100,2))
    pr('best val fold', int(np.argmax(va))+1, 'test',round(ta[np.argmax(va)]*100,2))
    for f in cv:
        pass
    # histories
    for i,h in enumerate(d['histories'],1):
        va_=np.array(h['val_accuracy']); tr=np.array(h['accuracy']); vl=np.array(h['val_loss'])
        pr(f'fold{i} epochs {len(tr)} maxtrain {tr.max()*100:.2f} lasttrain {tr[-1]*100:.2f} maxval {va_.max()*100:.2f} minvalloss {vl.min():.4f}@{int(vl.argmin())+1} val_at_minloss {va_[vl.argmin()]*100:.2f} lastval {va_[-1]*100:.2f} overfit_gap_last {(tr[-1]-va_[-1])*100:.2f}')
    pr('probs file check:')
    probs=np.load(P+f'/results/{m}_test_probs.npy')
    pr(' shape',probs.shape)
    for i in range(probs.shape[0]):
        pa=probs[i].argmax(1); pc=np.bincount(pa,minlength=4)
        pr(f'  fold{i+1} predicted counts {pc.tolist()} | sum {pc.sum()} | CM col sums (fold3 only): {cm.sum(0).tolist() if i==2 else ""}')
    pr('  fold3 probs-based acc %.4f, saved test_acc %.4f'%((probs[2].argmax(1)==np.repeat(np.arange(4),supp)).mean() if False else 0, cv[2]['test_acc']))
    pr('  fold3 pred counts vs CM col sums match:', np.bincount(probs[2].argmax(1),minlength=4).tolist()==cm.sum(0).tolist())
    # experiments
    pr('experiments:')
    for e in d['experiments']:
        pr(f" {e['group']:38s} {e['setting']:20s} ep={e['epochs_run']:3d} best={e['best_epoch']:3d} bestval={e['best_val_acc']*100:.2f} lasttr={e['last_train_acc']*100:.2f} lastval={e['last_val_acc']*100:.2f} test={e['test_acc']*100:.2f} min={e['seconds']/60:.1f}")
# paired test for ResNet vs EffNet test acc across folds
a=np.array([f['test_acc'] for f in r['models']['EfficientNetB0']['cv']]); b=np.array([f['test_acc'] for f in r['models']['ResNet50']['cv']])
pr('\npaired t (ResNet-Eff test acc over 5 folds):', stats.ttest_rel(b,a))
av=np.array([f['val_acc'] for f in r['models']['EfficientNetB0']['cv']]); bv=np.array([f['val_acc'] for f in r['models']['ResNet50']['cv']])
pr('paired t (val):', stats.ttest_rel(bv,av))
