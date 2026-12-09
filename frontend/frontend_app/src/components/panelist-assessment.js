// A reading-first view of existing evaluation data; no recalculation or model calls.
const labels = {
  soul: 'Soul', materialism: 'Materialism', passionit: 'PASSIONIT',
  frameworks: 'Civilizational, religious and secular frameworks',
};
const words = value => typeof value === 'string' ? value.replaceAll('_', ' ') : '';
const number = value => typeof value === 'number' && Number.isFinite(value);
function element(tag, className, text) {
  const node = document.createElement(tag);
  node.className = className;
  if (text != null) node.textContent = text;
  return node;
}
export function renderPanelistAssessment(assessment) {
  const section = element('section', 'panelist-assessment');
  const heading = element('h3', 'assessment-title', 'Ethical evaluation');
  const full = number(assessment.ethical_score);
  const partial = !full && number(assessment.partial_score?.value);
  const score = full ? assessment.ethical_score : partial ? assessment.partial_score.value : null;
  const coverage = number(assessment.evidence_coverage) ? assessment.evidence_coverage : assessment.partial_score?.evidence_coverage;
  const overview = element('div', 'assessment-metrics');
  for (const [label, value, detail] of [
    [full ? 'Ethical score' : 'Points earned', score === null ? 'Unavailable' : score.toFixed(2), score === null ? 'No numeric assessment' : 'out of 100'],
    ['Evidence coverage', number(coverage) ? `${coverage.toFixed(2)}%` : 'Unavailable', 'Weighted rubric coverage'],
    ['Assessment', full ? 'Complete' : partial ? 'Partial' : words(assessment.status) || 'Unavailable', full ? 'Coverage requirements met' : 'Read the evidence below'],
  ]) {
    const card = element('div', 'assessment-metric');
    card.append(element('span', 'assessment-metric-label', label), element('strong', 'assessment-metric-value', value), element('span', 'assessment-metric-detail', detail));
    overview.append(card);
  }
  section.append(heading, overview);
  if (!full && (partial || assessment.score_status === 'insufficient_evidence_coverage')) {
    section.append(element('p', 'assessment-explanation', 'This is a partial assessment, not a complete ethical score. Unassessed criteria earn no points; a low total can reflect limited evidence.'));
  }
  if (assessment.summary) section.append(element('p', 'assessment-summary', assessment.summary));
  if (assessment.score_breakdown) {
    const groups = element('div', 'assessment-groups');
    for (const [group, breakdown] of Object.entries(assessment.score_breakdown)) {
      const card = element('article', 'assessment-group');
      card.append(element('h4', '', labels[group] || words(group)), element('strong', '', number(breakdown.score) ? `${breakdown.score.toFixed(2)} / 100` : 'Unassessed'), element('p', '', `${breakdown.assessed_criteria} of ${breakdown.total_criteria} criteria assessed`));
      groups.append(card);
    }
    section.append(element('h4', 'assessment-section-label', 'Rubric breakdown'), groups);
  }
  const dimensions = Object.entries(assessment.dimensions || {}).filter(([, findings]) => Object.keys(findings).length);
  if (dimensions.length) {
    const details = element('details', 'assessment-evidence');
    details.append(element('summary', '', 'Criterion details and supporting evidence'));
    for (const [group, findings] of dimensions) {
      const groupSection = element('section', 'assessment-evidence-group');
      groupSection.append(element('h4', '', labels[group] || words(group)));
      for (const [criterion, finding] of Object.entries(findings)) {
        const card = element('article', 'assessment-finding');
        const header = element('header', '');
        header.append(element('h5', '', words(criterion)), element('span', 'assessment-finding-status', words(finding.status)));
        card.append(header);
        const breakdown = assessment.score_breakdown?.[group];
        const scored = breakdown?.criteria?.[criterion];
        if (number(scored?.normalized_value) && number(breakdown.weight) && breakdown.total_criteria > 0) {
          const maximum = 100 * breakdown.weight / breakdown.total_criteria;
          card.append(element('p', 'assessment-finding-score', assessment.score_version === '2.0' ? `${(scored.normalized_value * maximum).toFixed(2)} / ${maximum.toFixed(2)} points` : `${(scored.normalized_value * 100).toFixed(2)} / 100`));
        } else if (scored?.exclusion_reason) card.append(element('p', 'assessment-finding-score', `Not scored: ${words(scored.exclusion_reason)}`));
        if (finding.rationale) card.append(element('p', '', finding.rationale));
        for (const quote of finding.supporting_quotes || []) card.append(element('blockquote', '', quote));
        groupSection.append(card);
      }
      details.append(groupSection);
    }
    section.append(details);
  }
  if (assessment.scoring_thresholds) {
    const threshold = assessment.scoring_thresholds;
    section.append(element('p', 'assessment-footnote', `A full score requires ${Math.round(threshold.minimum_overall_coverage * 100)}% weighted evidence coverage overall and ${Math.round(threshold.minimum_group_coverage * 100)}% in each rubric group.`));
  }
  if (assessment.score_version) section.append(element('p', 'assessment-footnote', `Scoring version ${assessment.score_version}`));
  return section;
}
