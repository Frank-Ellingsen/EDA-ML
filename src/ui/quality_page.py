"""PART I: findings from the quality checks."""
import streamlit as st

from src import quality
from src.glossary import tip


@st.cache_data(show_spinner="Sjekker datakvaliteten...", max_entries=5)
def _check(df):
    return quality.check(df), quality.row_key(df)


def render(df):
    st.markdown("### 🔍 Hva bør du se på først?", help="Automatiske kontroller av alle kolonner. Funnene er forslag: du vet best hva som er riktig.")
    found, key = _check(df)
    if key:
        st.caption(f"Én rad per **{' + '.join(map(str, key))}**. Slå ikke sammen med en annen tabell uten å ta hensyn til det.")
    else:
        st.caption("Ingen kolonne, og ikke noe par av kolonner, skiller alle radene fra hverandre. Avklar hva én rad står for før du summerer.")
    if found.empty:
        st.success("Ingen manglende verdier, uteliggere, avkuttede målinger eller ulike skrivemåter funnet.")
        return
    st.dataframe(found, hide_index=True, width="stretch", column_config={
        "Alvor": st.column_config.TextColumn(help="Bør rettes: gir trolig feil tall. Vurder: kan være riktig. Til info: greit å vite."),
        "Funn": st.column_config.TextColumn(help=f"Avkuttet måling: {tip('Avkuttet måling')} Uteligger: {tip('Uteligger')}"),
        "Hva du kan gjøre": st.column_config.TextColumn(width="large")})
