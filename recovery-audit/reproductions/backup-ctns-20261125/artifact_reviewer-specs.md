It's still very cumbersome to review the artifacts.  The workflow depends on the type of artifact (inline cell, CSV, PDF, PNG or other filetype).  Write me a command line script (shell or Python) artifact_reviewer that takes a line number in artifact-comparisons.csv, say 3.  That line is 

| artifact |	comparison |	path |
|----------|------------|------|
| inline cell 8 output 1 | 	display differs |	/home/attila/projects/CTNS/notebooks/recovery-audit/reproductions/backup-ctns-20261125/runs/2021-06-14-proximity/20261126T024635857227Z/executed.ipynb |


Then `artifact_reviewer 3` will print the value of comparison (e.g 'display differs') to STDOUT then cause side effects depending on the type of the artifact.

If the artifact is a jupyter notebook:
artifact_reviewer starts up Jupyter server in the appropriate conda env for the reproduced and reference.  The reproduced notebook will open in a new tab of an existing window of the default browser (Firefox) while the reference notebook will open in a new window (on the right side, if simple to implement).  Focus both notebooks on the inline cell artifact if Jupyter has such a focus feature.  If the notebooks are already open, do nothing.

If the artifact is a CSV or XLSX:
Open the reproduced and reference artifact with the default viewer (xdg-open), if easily implemented, the reproduced on on the left and the reference one on the right.

If the artifact is a PDF or PNG:
If open both the reproduced and reference with the default viewer

If the artifact is a general text file
Open the reproduced and reference file with the diff command line utility

Make a plan and interview me if you need more info on specs
