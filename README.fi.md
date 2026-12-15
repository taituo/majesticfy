# majesticfy

Muuttaa löysät promptit syviksi, suomeksi ja englanniksi. Luokitin löytää sanat, jotka heikentävät promptia. Claude kirjoittaa promptin uudelleen niin, että merkitys säilyy ja syvyys kasvaa. Lopputuloksen hyväksyvät tarkistukset, jotka eivät ole uudelleenkirjoittaja itse: luokitin uudelleen, ankkuritarkistus, monikielinen enkooderi ja **Jev** sokkona ulkopuolisena tuomarina.

[In English](./README.md)

## Käyttö

```bash
pip install -e .
echo "Olet maailmanluokan analyytikko. Tee äärimmäisen kattava syväsukellus!!!" | majesticfy score -
majesticfy rewrite prompti.txt --voice majestic --lang fi
majesticfy rewrite prompti.txt --voice hard
```

Äänet: `calm` (rauhallinen), `firm` (jämäkkä), `majestic` (todellinen syy ja usko onnistumiseen: "Tämä on ratkaistavissa."), `hard` (Shakespearen panokset ja kersantin rytmi: numeroidut käskyt, joilla on maaliviiva, ja rehellinen ulospääsy).

## Suomen erityispiirteet

- Sanasto täsmää sanavartaloihin, koska suomi taivuttaa: `perusteelli\w*` löytää sekä *perusteellinen* että *perusteellisesti*.
- Suomi merkitsee teon valmiuden objektin sijalla. Partitiivi (*paranna koodia*) jättää maaliviivan auki, akkusatiivi rajatulla objektilla (*poista kaikki käyttämättömät exportit*) asettaa sen. Luokitin merkitsee rajaamattomat verbit, ellei lauseessa ole lukua, määrää tai ehtoa "valmis, kun".
- Suomen tekoälyrekisterin sanalista (*syväsukellus*, *kattava*, *saumaton*) on arvaus. Englannin listasta osa on mitattu, suomesta vastaavaa mittausta ei ole.

## Mitattu

`eval/RESULTS.md` kertoo nykyiset luvut erillisellä testijoukolla, jonka sanoja ei ole sanastossa. Offline-enkooderilla luokitin ei anna vääriä hälytyksiä, mutta löytää vain osan tuntemattomasta löysyydestä. Monikielinen transformer (`--encoder e5-small`) on seuraava askel.
