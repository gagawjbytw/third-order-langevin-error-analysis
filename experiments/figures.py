"""Regenerate the two figures using the CSV files produced by gaussian.py."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter

BASE = Path(__file__).resolve().parent
plt.rcParams.update({"font.family":"serif", "font.size":10, "mathtext.fontset":"cm",
                     "pdf.fonttype":42, "axes.linewidth":0.6})
styles = (("BUB", "#0072B2", "-", "o"), ("UBU", "#876100", ":", "s"))


def read(name):
    with (BASE/name).open() as f:
        return [{k:(v if k=="method" else float(v)) for k,v in r.items()}
                for r in csv.DictReader(f)]


def save(fig, name):
    fig.savefig(BASE.parent/name,metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def transition():
    data = read("transition.csv")
    fig, axes = plt.subplots(1,2,figsize=(6.6,2.8), sharey=True, layout="constrained")
    for offset,(name,col,line,marker) in enumerate(styles):
        rows = [r for r in data if r["method"]==name]
        steps = [r["h"] for r in rows]
        for ax, key in zip(axes, ("full","slow")):
            ax.loglog(steps,[r[key] for r in rows],color=col,linestyle=line,
                      marker=marker,markevery=(offset,2),markersize=4,linewidth=1.2,label=name)
    for ax,title,power,label,scale in zip(
            axes,(r"Full state $(X,V,Z)$",r"Slow marginal $(X,V)$"),
            (1.5,2),(r"$h^{3/2}$",r"$h^2$"),(0.3,0.6)):
        ax.loglog(steps,[scale*h**power for h in steps],"--",color="#555555",linewidth=0.9,label=label)
        ax.set(title=title,xlabel=r"Step size $h$")
        ax.minorticks_off()
        ax.grid(axis="y",color="#dddcd7",linewidth=0.45)
        ax.legend(loc="upper left",frameon=False)
    axes[0].set_ylabel(r"Stationary $\mathcal{W}_2$ error")
    save(fig,"gaussian_short_memory_bias.pdf")


def sweep():
    data = [r for r in read("memory_sweep.csv") if r["h"]==1e-4]
    fig, axes = plt.subplots(1,2,figsize=(6.6,2.72),layout="constrained")
    for ax,key,title in zip(axes,("normalized_full","normalized_slow"),
                         (r"Full state:  $\mathcal{W}_2/h^{3/2}$",
                          r"Slow marginal:  $\mathcal{W}_2/h^2$")):
        ax.set(title=title,xscale="log",xlabel=r"Step size / memory time  $h\xi$")
        ax.grid(axis="y",color="#dad9d5",linewidth=0.45)
        for i,(name,col,line,marker) in enumerate(styles):
            rows=[r for r in data if r["method"]==name]
            ax.plot([r["b"] for r in rows],[r[key] for r in rows],color=col,
                    linewidth=1.4,ls=line,marker=marker,markersize=3.6,
                    markevery=(i*4,8),label=name)
        for i,name in enumerate(("BAOAB","OBABO")):
            rows=[r for r in data if r["method"]==name]
            ax.plot([r["b"] for r in rows],[r[key] for r in rows],color="#555555",
                    linewidth=1.1,ls="--",label="BAOAB, OBABO" if not i else "_nolegend_")
        ax.set_xlim(0.009,110)
        ax.set_xticks([.01,.1,1,10,100])
    axes[0].set_yscale("log")
    axes[0].set_ylim(0.00085,0.32)
    axes[1].set_ylim(0.081,0.251)
    axes[1].yaxis.set_major_locator(FixedLocator([0.09,0.125,0.16,0.20,0.24]))
    axes[1].yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    axes[1].legend(loc="upper left",frameon=False,fontsize=9.5)
    for ax in axes:
        ax.minorticks_off()
    save(fig,"memory_sweep.pdf")


if __name__ == "__main__":
    transition()
    sweep()
