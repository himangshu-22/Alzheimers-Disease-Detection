"use strict";
// The two bundled XGBoost exports have dense float inputs, no missing values,
// base_score 0.5, and gbtree classifiers with no categorical splits.
function predictRow(model, row) {
    const forest = model.learner.gradient_booster.model;
    const multi = Number(model.learner.learner_model_param.num_class);
    const score = new Float32Array(multi || 1);
    if (multi) score.fill(0.5);
    for (let t=0; t<forest.trees.length; t++) {
        const tree = forest.trees[t];
        let j=0;
        while (tree.left_children[j] !== -1) {
            const less = Math.fround(row[tree.split_indices[j]]) < Math.fround(tree.split_conditions[j]);
            j = less ? tree.left_children[j] : tree.right_children[j];
        }
        score[forest.tree_info[t]] += Math.fround(tree.split_conditions[j]);
    }
    return multi ? score.indexOf(Math.max(...score)) : Number(score[0] > 0);
}
function vote(model, rows, n) {
    const predictions = rows.map(row => predictRow(model, row));
    const counts = Array(n).fill(0);
    predictions.forEach(k => counts[k]++);
    const max = Math.max(...counts);
    const winner = counts.indexOf(max) === counts.lastIndexOf(max) ? counts.indexOf(max) : -1;
    return {predictions, counts, winner, max};
}
function classify(models, rows){
    const first = vote(models[0], rows, 2);
    const second = first.winner === 1 ? vote(models[1],rows,3) : null;
    return {first,second};
}
if (typeof module !== "undefined") module.exports = {classify, vote};

