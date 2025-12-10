from nilearn import plotting
from nilearn.datasets import load_mni152_template
from IPython.display import display

tmpl = load_mni152_template()  # MNI152 T1 2mm

# paths from your output
rev = "outputs_speech_explain/explain/attribution_class-00_reversed.nii.gz"
sen = "outputs_speech_explain/explain/attribution_class-01_sentences.nii.gz"
wor = "outputs_speech_explain/explain/attribution_class-02_words.nii.gz"

# Static PNGs
plotting.plot_stat_map(rev, bg_img=tmpl, display_mode="ortho", threshold=0, title="reversed")
plotting.plot_stat_map(sen, bg_img=tmpl, display_mode="ortho", threshold=0, title="sentences")
plotting.plot_stat_map(wor, bg_img=tmpl, display_mode="ortho", threshold=0, title="words")

# Interactive widget (pan/zoom in the notebook)
view = plotting.view_img(sen, bg_img=tmpl, threshold=0)  # returns an HTML viewer
display(view)
