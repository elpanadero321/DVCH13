#!/usr/bin/env python3
import os, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
FIGDIR = "figures"; os.makedirs(FIGDIR, exist_ok=True)
components = [
    {"name": "Late-time real-data MCMC + evidence (executed)", "status": "executed", "available": True},
    {"name": "Planck TTTEEE + low-l + lowE + lensing v2 (executed)", "status": "executed", "available": True},
    {"name": "CAMB background-patched v2 + PPF (executed)", "status": "executed", "available": True},
    {"name": "UV-HDE joint chains + minimizations (executed)", "status": "executed", "available": True},
    {"name": "Planck-only interacting global re-minimization", "status": "pending", "available": False},
    {"name": "deltaQ != 0 photon-baryon hierarchy", "status": "pending", "available": False},
    {"name": "Joint chains converged to R-1 < 0.01", "status": "pending", "available": False},
]
def main():
    pd.DataFrame(components).to_csv("dvch_cmb_class_camb_mcmc_status.csv", index=False)
    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    names=[c["name"] for c in components]; avail=[c["available"] for c in components]
    colors=['#4ECDC4' if a else '#FF6B6B' for a in avail]
    y=np.arange(len(names))
    ax.barh(y,[1]*len(names),color=colors,edgecolor='black',lw=0.5,alpha=0.85)
    ax.set_yticks(y); ax.set_yticklabels(names,fontsize=10)
    ax.set_xticks([]); ax.set_xlim(0,1)
    ax.set_title("DVCH analysis pipeline -- executed vs pending status", fontsize=13, fontweight="bold", pad=12)
    for i,a in enumerate(avail):
        ax.text(0.5,i,"Executed" if a else "Pending / open",ha='center',va='center',fontsize=10,fontweight='bold')
    ax.legend(handles=[Patch(facecolor='#4ECDC4',label='Executed'),Patch(facecolor='#FF6B6B',label='Pending / open')],loc='lower right',fontsize=9)
    fig.subplots_adjust(left=0.44,right=0.97,top=0.90,bottom=0.08)
    fig.savefig(f"{FIGDIR}/dvch_cmb_class_camb_mcmc_status.png",dpi=150,bbox_inches='tight',pad_inches=0.15)
    plt.close(fig)
if __name__=="__main__": main()
